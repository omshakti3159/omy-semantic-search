#include "onnx_embedding_model.hpp"
#include <cmath>
#include <iostream>
#include <memory>
#include <numeric>
#include <vector>

// Simple cosine similarity implementation
float cosine_similarity(const std::vector<float> &a,
                        const std::vector<float> &b) {
  if (a.size() != b.size())
    return 0.0f;
  float dot = std::inner_product(a.begin(), a.end(), b.begin(), 0.0f);
  float na = std::sqrt(std::inner_product(a.begin(), a.end(), a.begin(), 0.0f));
  float nb = std::sqrt(std::inner_product(b.begin(), b.end(), b.begin(), 0.0f));
  return (na == 0.0f || nb == 0.0f) ? 0.0f : dot / (na * nb);
}

int main() {
  try {
    std::cout << "Loading model...\n";
    auto model = std::make_shared<search::OnnxEmbeddingModel>(
        "resources/model.onnx", "resources/vocab.txt");

    std::string query = "i want to add color to my dishes";
    std::vector<std::pair<std::string, std::string>> categories = {
        {"beauty", "beauty makeup cosmetics personal care"},
        {"fragrances", "fragrances perfumes scents cologne"},
        {"furniture", "furniture home decor tables chairs beds sofas"},
        {"groceries",
         "groceries food cooking ingredients vegetables meat fruit"}};

    std::cout << "Query: \"" << query << "\"\n";
    std::cout << "--------------------------------\n";

    auto q_vec = model->embed(query);

    for (const auto &[name, desc] : categories) {
      auto cat_vec = model->embed(desc);
      float score = cosine_similarity(q_vec, cat_vec);
      std::cout << "Category: " << name << " (" << desc
                << ") \tScore: " << score << "\n";
    }

  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
