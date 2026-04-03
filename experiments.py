EXPERIMENTS = [
    {
        "version": "v1",
        "chunking": "recursive",
        "chunk_size": 500,
        "overlap": 50,
        "embedding": "text-embedding-3-small"
    },
    {
        "version": "v2",
        "chunking": "recursive",
        "chunk_size": 1000,
        "overlap": 100,
        "embedding": "text-embedding-3-small"
    },
    {
        "version": "v3",
        "chunking": "semantic",
        "embedding": "text-embedding-3-small"
    },
    {
        "version": "v4",
        "chunking": "structure",
        "embedding": "text-embedding-3-large"
    }
]