# Semantic Search Engine (C++)

A high-performance semantic search engine built with C++20, Crow (HTTP server), and nlohmann/json. It currently uses a placeholder embedding model for demonstration purposes.

## Prerequisites

- **C++ Compiler**: Clang 10+ or GCC 10+ (C++20 support required)
- **CMake**: Version 3.15 or newer
- **macOS**: Command Line Tools installed (`xcode-select --install`)

## Build Instructions

1.  **Clone the repository** (if you haven't already):

    ```bash
    git clone <repository_url>
    cd search-engine
    ```

2.  **Configure the project**:

    ```bash
    cmake -S . -B build
    ```

3.  **Build the executable**:
    ```bash
    cmake --build build -j$(sysctl -n hw.ncpu)
    ```

## Running the Server

Start the server from the project root:

```bash
./build/SemanticSearchEngine
```

You should see output similar to:

```text
═══════════════════════════════════════════
   Semantic Search Engine  v1.0.0
═══════════════════════════════════════════

✅  Embedding model loaded (dim=128)
✅  Search engine initialised
🔍  Semantic Search Engine starting on port 8081
```

## API Usage

The server listens on `http://localhost:8081`.

### 1. Health Check

Verify the server is running.

```bash
curl http://localhost:8081/health
```

**Response:** `{"status":"ok"}`

### 2. Add a Document

Index a new document. The ID is automatically generated.

```bash
curl -X POST http://localhost:8081/api/documents \
     -H "Content-Type: application/json" \
     -d '{
           "title": "Machine Learning",
           "content": "Machine learning is a field of inquiry devoted to understanding and building methods that learn.",
           "metadata": {"category": "CS", "author": "Wiki"}
         }'
```

**Response:** `{"id":"<generated_id>","message":"Document indexed successfully"}`

### 3. Search

Perform a semantic search.

```bash
curl -X POST http://localhost:8081/api/search \
     -H "Content-Type: application/json" \
     -d '{
           "query": "artificial intelligence",
           "top_k": 3
         }'
```

**Response:**

```json
[
  {
    "id": "<id>",
    "title": "Machine Learning",
    "content": "Machine learning is a field of inquiry...",
    "score": 0.85,
    "metadata": { "category": "CS", "author": "Wiki" }
  }
]
```

### 4. Index Stats

Get the total count of indexed documents.

```bash
curl http://localhost:8081/api/stats
```

**Response:** `{"document_count":1,"status":"running"}`

## Project Structure

- `src/`: Source code (`main.cpp`, `server.cpp`, `engine.cpp`, `embedding_model.cpp`)
- `include/`: Header files
- `CMakeLists.txt`: Build configuration
- `build/`: Build artifacts (created by CMake)
