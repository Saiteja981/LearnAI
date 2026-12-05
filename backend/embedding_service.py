from fastembed import TextEmbedding


MODEL = "BAAI/bge-small-en-v1.5"

model = TextEmbedding(model_name=MODEL)


def generate_embedding(text: str):

    return next(model.embed([text])).tolist()


def generate_embeddings(texts: list[str]):

    if not texts:
        return []

    return [
        embedding.tolist()
        for embedding in model.embed(texts)
    ]