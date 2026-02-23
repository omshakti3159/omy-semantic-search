#pragma once

#include "engine.hpp"
#include <memory>
#include <cstdint>

namespace search {

/**
 * @brief Set up and start the Crow HTTP server exposing the search API.
 *
 * Endpoints:
 *   POST /api/documents    – add a document
 *   POST /api/search       – run a semantic query
 *   GET  /api/stats        – index statistics
 *   GET  /health           – health-check
 */
void start_server(std::shared_ptr<SearchEngine> engine, uint16_t port = 8080);

} // namespace search
