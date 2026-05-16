# -*- coding: utf-8 -*-
#!/usr/bin/env python

"""
@Project Name: MH-Med

@File Name: configuration.py
@Software:  Python
@Time:      May/2026
@Author:    Rui Xu
@Contact:   rxu@kth.se
@Version:   0.3.2
@Description: Store sensitive information and hyperparameters
"""

# API Keys
GEMINI_API_KEY = "AIzaSyBdTPqt4RpQvOc676Z1v_OuEkDsqhrJd9k"

# Neo4j Database Credentials
NEO4J_URI = "bolt://localhost:7687"
NEO4J_BLOOM_URI = "http://localhost:7474/bloom"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "12345678"

# Model Configuration
EMBEDDING_MODEL = "models/text-embedding-004"
GENERATION_MODEL = "gemini-2.5-flash"

# Cache Configuration
EMB_FILE = "graph_emb.pkl"

# Retrieval Hyperparameters
# Similarity thresholds
SIMILARITY_THRESHOLD = 0.35
KEYWORD_SIMILARITY_THRESHOLD = 0.35

# Query parameters
DEFAULT_QUERY_DEPTH = 2
MAX_RETRIEVAL_RESULTS = 200