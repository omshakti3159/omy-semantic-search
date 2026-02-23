#include "engine.hpp"
#include "onnx_embedding_model.hpp" // Note: updated path to include/onnx_embedding_model.hpp if strictly needed, but INCLUDE_DIRECTORIES handles 'onnx_embedding_model.hpp'
#include "server.hpp"

#include <iostream>
#include <memory>

int main() {
  std::cout << "═══════════════════════════════════════════\n";
  std::cout << "   Semantic Search Engine  v1.0.0\n";
  std::cout << "═══════════════════════════════════════════\n\n";

  // 1. Load the ONNX embedding model
  std::cout << "⏳  Loading ONNX model (all-MiniLM-L6-v2)...\n";
  std::shared_ptr<search::IEmbeddingModel> embedding_model;
  try {
    // Models are in resources/ relative to execution directory
    embedding_model = std::make_shared<search::OnnxEmbeddingModel>(
        "resources/model.onnx", "resources/vocab.txt");
  } catch (const std::exception &e) {
    std::cerr << "❌  Failed to load model: " << e.what() << "\n";
    return 1;
  }

  std::cout << "✅  Embedding model loaded (dim="
            << embedding_model->embedding_dim() << ")\n";

  // 2. Create the search engine
  auto engine = std::make_shared<search::SearchEngine>(embedding_model);

  std::cout << "✅  Search engine initialised\n";

  // 3. Start the HTTP server
  const uint16_t port = 8081;
  search::start_server(engine, port);

  return 0;
}
