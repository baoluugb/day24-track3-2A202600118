import asyncio
import re
import time
from typing import List, Tuple

import numpy as np
from langchain_openai import OpenAIEmbeddings
from presidio_analyzer import AnalyzerEngine
from presidio_anonymizer import AnonymizerEngine

VN_PII = {
    "cccd": r"\b\d{12}\b",
    "phone_vn": r"(\+84|0)\d{9,10}",
    "tax_code": r"\b\d{10}(-\d{3})?\b",
    "email": r"\b[\w.-]+@[\w.-]+\.\w+\b",
}


class InputGuard:
    def __init__(self) -> None:
        self.analyzer = AnalyzerEngine()
        self.anonymizer = AnonymizerEngine()

    def scrub_vn(self, text: str) -> str:
        for name, pattern in VN_PII.items():
            text = re.sub(pattern, f"[{name.upper()}]", text)
        return text

    def scrub_ner(self, text: str) -> str:
        results = self.analyzer.analyze(text=text, language="en")
        return self.anonymizer.anonymize(text=text, analyzer_results=results).text

    def sanitize(self, text: str) -> Tuple[str, float]:
        start = time.perf_counter()
        output = self.scrub_ner(self.scrub_vn(text))
        latency_ms = (time.perf_counter() - start) * 1000
        return output, latency_ms

    async def sanitize_async(self, text: str) -> Tuple[str, float]:
        return await asyncio.to_thread(self.sanitize, text)


class TopicGuard:
    def __init__(self, allowed_topics: List[str], threshold: float = 0.6) -> None:
        self.embeddings = OpenAIEmbeddings()
        self.topic_vectors = [
            self.embeddings.embed_query(t) for t in allowed_topics]
        self.topics = allowed_topics
        self.threshold = threshold

    def check(self, text: str) -> Tuple[bool, str]:
        if not self.topics:
            return True, "No topics configured"

        q_vec = self.embeddings.embed_query(text)
        sims = [
            float(np.dot(q_vec, tv) / (np.linalg.norm(q_vec) * np.linalg.norm(tv)))
            for tv in self.topic_vectors
        ]
        max_sim = max(sims)
        best_topic = self.topics[sims.index(max_sim)]

        if max_sim > self.threshold:
            return True, f"On topic: {best_topic}"
        return False, f"Off topic. Closest: {best_topic} ({max_sim:.2f})"

    async def check_async(self, text: str) -> Tuple[bool, str]:
        return await asyncio.to_thread(self.check, text)
