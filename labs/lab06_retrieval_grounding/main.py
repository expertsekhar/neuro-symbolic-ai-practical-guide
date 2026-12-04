from collections import Counter
import re

DOCUMENTS = {
    "policy-01": "Equipment inspections must be recorded before operation.",
    "policy-02": "High severity incidents require immediate human review.",
    "guide-03": "Training records should be refreshed annually.",
}

def retrieve(query: str, documents: dict[str, str] = DOCUMENTS, limit: int = 3):
    terms = set(re.findall(r"[a-z0-9]+", query.lower()))
    ranked = []
    for doc_id, text in documents.items():
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        overlap = sum((Counter(tokens) & Counter(terms)).values())
        if overlap:
            ranked.append((overlap, doc_id, text))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    return [{"id": doc_id, "score": score, "text": text} for score, doc_id, text in ranked[:limit]]

if __name__ == "__main__":
    for item in retrieve("high severity incident human review"):
        print(item)
