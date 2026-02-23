#include "server.hpp"
#include <crow.h>
#include <nlohmann/json.hpp>

#include <iostream>
#include <string>

using json = nlohmann::json;

// ── CORS Middleware ──────────────────────────────────────────────────────────
// Runs after every handler and stamps CORS headers onto the response.
// This also intercepts OPTIONS preflight requests before they hit a route.
struct CORSMiddleware {
  struct context {};

  void before_handle(crow::request &req, crow::response &res, context &) {
    if (req.method == crow::HTTPMethod::OPTIONS) {
      res.add_header("Access-Control-Allow-Origin", "*");
      res.add_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
      res.add_header("Access-Control-Allow-Headers", "Content-Type");
      res.code = 204;
      res.end();
    }
  }

  void after_handle(crow::request &, crow::response &res, context &) {
    res.add_header("Access-Control-Allow-Origin", "*");
    res.add_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
    res.add_header("Access-Control-Allow-Headers", "Content-Type");
  }
};
// ────────────────────────────────────────────────────────────────────────────

namespace search {

void start_server(std::shared_ptr<SearchEngine> engine, uint16_t port) {
  crow::App<CORSMiddleware> app;

  // ── Health Check ─────────────────────────────────────────────────────
  CROW_ROUTE(app, "/health")
  ([]() {
    json resp = {{"status", "ok"}};
    return crow::response(200, resp.dump());
  });

  // ── Index Stats ──────────────────────────────────────────────────────
  CROW_ROUTE(app, "/api/stats")
  ([&engine]() {
    json resp = {{"document_count", engine->document_count()},
                 {"status", "running"}};
    return crow::response(200, resp.dump());
  });

  // ── Add Document ─────────────────────────────────────────────────────
  CROW_ROUTE(app, "/api/documents")
      .methods(crow::HTTPMethod::POST)([&engine](const crow::request &req) {
        try {
          auto body = json::parse(req.body);

          std::string title = body.value("title", "");
          std::string content = body.value("content", "");
          json metadata = body.value("metadata", json::object());

          if (content.empty()) {
            json err = {{"error", "\"content\" field is required"}};
            return crow::response(400, err.dump());
          }

          std::string id = engine->add_document(title, content, metadata);

          json resp = {{"id", id},
                       {"message", "Document indexed successfully"}};
          return crow::response(201, resp.dump());
        } catch (const std::exception &e) {
          json err = {{"error", e.what()}};
          return crow::response(400, err.dump());
        }
      });

  // ── Semantic Search ──────────────────────────────────────────────────
  CROW_ROUTE(app, "/api/search")
      .methods(crow::HTTPMethod::POST)([&engine](const crow::request &req) {
        try {
          auto body = json::parse(req.body);

          std::string query = body.value("query", "");
          size_t top_k = body.value("top_k", 5);

          std::optional<std::string> category = std::nullopt;
          if (body.contains("category")) {
            category = body["category"].get<std::string>();
          }

          if (query.empty()) {
            json err = {{"error", "\"query\" field is required"}};
            return crow::response(400, err.dump());
          }

          auto results = engine->search(query, top_k, category);

          json resp = json::array();
          for (const auto &r : results) {
            resp.push_back({{"id", r.id},
                            {"title", r.title},
                            {"content", r.content},
                            {"score", r.score},
                            {"metadata", r.metadata}});
          }

          return crow::response(200, resp.dump());
        } catch (const std::exception &e) {
          json err = {{"error", e.what()}};
          return crow::response(400, err.dump());
        }
      });

  // ── Start ────────────────────────────────────────────────────────────
  std::cout << "🔍  Semantic Search Engine starting on port " << port << "\n";
  app.port(port).multithreaded().run();
}

} // namespace search
