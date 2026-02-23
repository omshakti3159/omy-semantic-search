#pragma once

#include <string>
#include <vector>

namespace search {

// A fixed-size floating-point vector representing a semantic embedding.
using Embedding = std::vector<float>;

/**
 * @brief Abstract interface for generating semantic embeddings from text.
 *
 * Implementations may use local models (ONNX Runtime) or remote APIs
 * (OpenAI, HuggingFace) to produce vector representations of text.
 */
class IEmbeddingModel {
public:
    virtual ~IEmbeddingModel() = default;

    /**
     * @brief Generate an embedding vector for a single text string.
     * @param text  The input text to embed.
     * @return      A floating-point vector of dimension `embedding_dim()`.
     */
    virtual Embedding embed(const std::string& text) = 0;

    /**
     * @brief Generate embeddings for a batch of texts.
     * @param texts  A vector of input strings.
     * @return       A vector of embeddings, one per input string.
     */
    virtual std::vector<Embedding> embed_batch(const std::vector<std::string>& texts) = 0;

    /**
     * @brief The dimensionality of the vectors produced by this model.
     */
    virtual size_t embedding_dim() const = 0;
};

/**
 * @brief A simple placeholder embedding model for development/testing.
 *
 * Generates a deterministic pseudo-random vector based on the text hash.
 * Replace this with a real model for production use.
 */
class PlaceholderEmbeddingModel : public IEmbeddingModel {
public:
    explicit PlaceholderEmbeddingModel(size_t dim = 128);

    Embedding embed(const std::string& text) override;
    std::vector<Embedding> embed_batch(const std::vector<std::string>& texts) override;
    size_t embedding_dim() const override;

private:
    size_t dim_;
};

} // namespace search
