#include "engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>

namespace search {

// ─── Sub-category tag lookup
// ────────────────────────────────────────────────── Maps detected sub-category
// intent → the set of tag words that belong to it. Used to selectively boost
// only the right sub-type of groceries.
static const std::unordered_map<std::string, std::vector<std::string>>
    kSubCategoryTags = {
        {"groceries_vegetables",
         {"vegetables", "vegetable", "produce", "greens", "fresh", "pepper",
          "cucumber", "tomato", "lettuce", "broccoli", "kale", "chili"}},
        {"groceries_meat",
         {"meat", "beef", "chicken", "fish", "steak", "poultry", "seafood",
          "protein"}},
        {"groceries_dairy",
         {"dairy", "milk", "eggs", "egg", "cheese", "butter", "yogurt"}},
        {"groceries_beverages",
         {"beverages", "beverage", "juice", "drinks", "water", "soda", "tea",
          "coffee"}},
        {"groceries_snacks",
         {"snacks", "snack", "candy", "sweets", "dessert", "ice cream", "honey",
          "jam"}},
        {"groceries_pet",
         {"pet", "dog", "cat", "animal", "kibble", "feline", "canine"}},
};
// ─────────────────────────────────────────────────────────────────────────────

SearchEngine::SearchEngine(std::shared_ptr<IEmbeddingModel> model)
    : model_(std::move(model)) {
  if (!model_) {
    throw std::invalid_argument(
        "SearchEngine requires a non-null embedding model");
  }

  std::vector<std::pair<std::string, std::string>> categories = {
      {"beauty",
       "beauty makeup cosmetics lipstick mascara eyeshadow personal care"},
      {"fragrances", "fragrances perfumes scents cologne eau de parfum"},
      {"furniture", "furniture home decor tables chairs beds sofas wooden"},
      {"groceries", "groceries food cooking ingredients supermarket"},
      {"groceries_vegetables", "vegetables fresh produce greens cucumber "
                               "pepper tomato lettuce broccoli kale"},
      {"groceries_meat",
       "meat chicken beef fish steak poultry seafood protein"},
      {"groceries_dairy", "dairy milk eggs cheese butter yogurt"},
      {"groceries_beverages", "beverages juice drinks water soda tea coffee"},
      {"groceries_snacks", "snacks candy sweets dessert ice cream honey jam"},
      {"groceries_pet", "pet food dog food cat food animal supplies kibble"},
  };

  for (const auto &[name, desc] : categories) {
    category_embeddings_[name] = model_->embed(desc);
  }
}

// ─── Add Document ────────────────────────────────────────────────────────────

std::string SearchEngine::add_document(const std::string &title,
                                       const std::string &content,
                                       const nlohmann::json &metadata) {
  std::string blob = title + " " + content;
  Embedding emb = model_->embed(blob);

  Document doc;
  doc.id = generate_id();
  doc.title = title;
  doc.content = content;
  doc.embedding = std::move(emb);
  doc.metadata = metadata;

  std::string id = doc.id;
  {
    std::lock_guard<std::mutex> lock(mu_);
    documents_[id] = std::move(doc);
  }
  return id;
}

// ─── Helpers ─────────────────────────────────────────────────────────────────

static std::vector<std::string> tokenise(const std::string &text) {
  std::vector<std::string> tokens;
  std::string cur;
  for (char c : text) {
    if (std::isalnum(static_cast<unsigned char>(c))) {
      cur += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    } else if (!cur.empty()) {
      tokens.push_back(cur);
      cur.clear();
    }
  }
  if (!cur.empty())
    tokens.push_back(cur);
  return tokens;
}

// Collect all words from document's tags + title into one bag.
static std::vector<std::string> doc_word_bag(const nlohmann::json &metadata,
                                             const std::string &title) {
  std::vector<std::string> words = tokenise(title);
  if (metadata.contains("tags") && metadata["tags"].is_array()) {
    for (const auto &tag : metadata["tags"]) {
      auto tw = tokenise(tag.get<std::string>());
      words.insert(words.end(), tw.begin(), tw.end());
    }
  }
  return words;
}

// Returns true if any word from `needle_words` appears in `haystack`.
static bool has_any_tag(const std::vector<std::string> &needle_words,
                        const std::vector<std::string> &haystack) {
  for (const auto &w : needle_words)
    if (std::find(haystack.begin(), haystack.end(), w) != haystack.end())
      return true;
  return false;
}

// Boost [0, 0.20] based on query–token literal matches in tags/title.
static float lexical_tag_boost(const std::vector<std::string> &query_tokens,
                               const std::vector<std::string> &doc_words) {
  if (query_tokens.empty() || doc_words.empty())
    return 0.0f;
  int hits = 0;
  for (const auto &qt : query_tokens)
    if (std::find(doc_words.begin(), doc_words.end(), qt) != doc_words.end())
      ++hits;
  return std::min(0.20f,
                  0.20f * (static_cast<float>(hits) / query_tokens.size()));
}

// ─── Search ──────────────────────────────────────────────────────────────────

std::vector<SearchResult>
SearchEngine::search(const std::string &query, size_t top_k,
                     std::optional<std::string> category) {
  Embedding query_emb = model_->embed(query);
  auto query_tokens = tokenise(query);

  std::optional<std::string> auto_category;
  float auto_confidence = 0.0f;

  if (!category.has_value())
    auto_category = detect_intent(query_emb, auto_confidence);

  // Is the detected intent a fine-grained sub-category (e.g.
  // "groceries_vegetables")?
  bool has_sub_intent = auto_category.has_value() &&
                        auto_category->find('_') != std::string::npos;

  // Tag words that define the detected sub-category (empty if no sub-intent).
  std::vector<std::string> sub_cat_tags;
  if (has_sub_intent) {
    auto it = kSubCategoryTags.find(*auto_category);
    if (it != kSubCategoryTags.end())
      sub_cat_tags = it->second;
  }

  std::vector<SearchResult> results;

  {
    std::lock_guard<std::mutex> lock(mu_);
    results.reserve(documents_.size());

    for (const auto &[id, doc] : documents_) {
      // 1. Manual category filter (strict)
      if (category.has_value()) {
        auto it = doc.metadata.find("category");
        if (it == doc.metadata.end() || *it != *category)
          continue;
      }

      float score = cosine_similarity(query_emb, doc.embedding);
      auto words = doc_word_bag(doc.metadata, doc.title);

      // 2. Sub-category aware boosting
      if (!category.has_value() && auto_category.has_value()) {
        // Base category of detected intent ("groceries_vegetables" →
        // "groceries")
        std::string cat_base =
            auto_category->substr(0, auto_category->find('_'));

        auto meta_cat = doc.metadata.find("category");
        bool same_base_cat =
            (meta_cat != doc.metadata.end() && *meta_cat == cat_base);

        if (has_sub_intent && same_base_cat) {
          // Doc is in the right top-level category — check sub-type match
          bool sub_match =
              !sub_cat_tags.empty() && has_any_tag(sub_cat_tags, words);
          if (sub_match) {
            score += 0.35f; // Strong boost: correct sub-type
          } else {
            score -= 0.10f; // Mild penalty: wrong sub-type within same category
          }
        } else if (!has_sub_intent && same_base_cat) {
          score += 0.15f; // Generic category-level boost (no sub-type known)
        }
      }

      // 3. Lexical query-token boost (query word literally in tags/title)
      score += lexical_tag_boost(query_tokens, words);

      results.push_back({doc.id, doc.title, doc.content, score, doc.metadata});
    }
  }

  std::sort(results.begin(), results.end(),
            [](const SearchResult &a, const SearchResult &b) {
              return a.score > b.score;
            });

  if (results.size() > top_k)
    results.resize(top_k);
  return results;
}

// ─── Utilities ───────────────────────────────────────────────────────────────

size_t SearchEngine::document_count() const {
  std::lock_guard<std::mutex> lock(mu_);
  return documents_.size();
}

float SearchEngine::cosine_similarity(const Embedding &a,
                                      const Embedding &b) const {
  if (a.size() != b.size())
    return 0.0f;
  float dot = std::inner_product(a.begin(), a.end(), b.begin(), 0.0f);
  float na = std::sqrt(std::inner_product(a.begin(), a.end(), a.begin(), 0.0f));
  float nb = std::sqrt(std::inner_product(b.begin(), b.end(), b.begin(), 0.0f));
  if (na == 0.0f || nb == 0.0f)
    return 0.0f;
  return dot / (na * nb);
}

std::optional<std::string>
SearchEngine::detect_intent(const Embedding &query_emb,
                            float &confidence) const {
  std::string best_cat;
  float max_score = 0.0f;
  for (const auto &[cat, emb] : category_embeddings_) {
    float score = cosine_similarity(query_emb, emb);
    if (score > max_score) {
      max_score = score;
      best_cat = cat;
    }
  }
  confidence = max_score;
  if (max_score > 0.15f)
    return best_cat;
  return std::nullopt;
}

std::string SearchEngine::generate_id() const {
  auto now = std::chrono::high_resolution_clock::now();
  auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                now.time_since_epoch())
                .count();
  std::mt19937_64 rng(static_cast<uint64_t>(ns));
  std::uniform_int_distribution<uint64_t> dist;
  std::ostringstream oss;
  oss << std::hex << dist(rng);
  return oss.str();
}

} // namespace search
