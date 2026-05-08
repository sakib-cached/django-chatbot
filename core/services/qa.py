from transformers import AutoModelForQuestionAnswering, AutoTokenizer
import torch
from .ingestion import VectorStore


class QAService:
    _instance = None

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        self.store = VectorStore.get_instance()
        self.device = 0 if torch.cuda.is_available() else -1
        self.model_name = "deepset/roberta-base-squad2"
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForQuestionAnswering.from_pretrained(self.model_name)
        if self.device >= 0:
            self.model.to(f'cuda:{self.device}')

    def retrieve_context(self, question: str, top_k: int = 5):
        query_embedding = self.store.embedding_model.encode([question]).tolist()
        results = self.store.collection.query(
            query_embeddings=query_embedding,
            n_results=top_k
        )
        return results

    def ask(self, question: str, top_k: int = 5):
        results = self.retrieve_context(question, top_k)

        if not results['documents'] or not results['documents'][0]:
            return {"answer": "I found no relevant context in the documents.", "source_pages": [], "score": 0.0}

        retrieved_texts = results['documents'][0]
        metadatas = results['metadatas'][0]

        flat_context = " ".join(retrieved_texts)[:3000]

        # Tokenize inputs
        inputs = self.tokenizer(question, flat_context, return_tensors="pt", truncation=True, max_length=512)
        if self.device >= 0:
            inputs = {k: v.to(f'cuda:{self.device}') for k, v in inputs.items()}

        # Get predictions
        with torch.no_grad():
            outputs = self.model(**inputs)

        answer_start_scores = outputs.start_logits
        answer_end_scores = outputs.end_logits

        answer_start = torch.argmax(answer_start_scores)
        answer_end = torch.argmax(answer_end_scores) + 1

        answer = self.tokenizer.convert_tokens_to_string(
            self.tokenizer.convert_ids_to_tokens(inputs["input_ids"][0][answer_start:answer_end])
        )

        # Calculate confidence score
        confidence = float((torch.max(answer_start_scores) + torch.max(answer_end_scores)) / 2)

        source_pages = set()
        for meta in metadatas:
            for p in range(meta['start_page'], meta['end_page'] + 1):
                source_pages.add(p)

        return {
            "answer": answer,
            "source_pages": sorted(list(source_pages)),
            "score": round(confidence, 3)
        }
