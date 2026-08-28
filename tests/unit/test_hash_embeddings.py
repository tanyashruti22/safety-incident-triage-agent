import math

from safety_agent.rag.embeddings import HashEmbeddingProvider


async def test_embeddings_are_deterministic_across_calls():
    provider = HashEmbeddingProvider(dimension=64)
    a = await provider.embed_batch(["forklift near pedestrian"])
    b = await provider.embed_batch(["forklift near pedestrian"])
    assert a == b


async def test_embeddings_are_unit_normalized():
    provider = HashEmbeddingProvider(dimension=64)
    [vec] = await provider.embed_batch(["some SOP text about lockout tagout procedures"])
    norm = math.sqrt(sum(v * v for v in vec))
    assert 0.99 <= norm <= 1.01


async def test_similar_texts_are_closer_than_unrelated_texts():
    provider = HashEmbeddingProvider(dimension=256)
    [a, b, c] = await provider.embed_batch(
        [
            "forklift operators must sound the horn at blind corners",
            "forklift drivers must use the horn near intersections",
            "chemical containers must be labeled per hazard communication",
        ]
    )

    def cosine(x, y):
        return sum(xi * yi for xi, yi in zip(x, y, strict=True))

    assert cosine(a, b) > cosine(a, c)


async def test_empty_text_yields_zero_vector():
    provider = HashEmbeddingProvider(dimension=32)
    [vec] = await provider.embed_batch([""])
    assert all(v == 0.0 for v in vec)
