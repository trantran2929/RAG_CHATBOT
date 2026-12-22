from qdrant_client import QdrantClient
import torch
from dotenv import load_dotenv
from huggingface_hub import login
import os
from sentence_transformers import CrossEncoder, SentenceTransformer
import numpy as np
from langchain.chat_models import init_chat_model
from modules.utils.redis_client import create_redis_client
from modules.utils import qdrant_schema, sparse_encoder

# Load biến môi trường
load_dotenv()
hf_token = os.getenv("HF_TOKEN")
if hf_token:
    login(token=hf_token)

# Disable Torch Dynamo
os.environ['TORCH_COMPILE_DEBUG'] = '0'
os.environ['TORCHDYNAMO_DISABLE'] = '1'
torch._dynamo.config.suppress_errors = True


class QdrantServices:
    """Chỉ giữ client; collection được tạo/kiểm tra sau khi biết chiều của model
    embedding (xem cuối phần EmbedderServices)."""

    def __init__(self, collection_name: str | None = None):
        host = os.getenv("QDRANT_HOST", "localhost")
        port = int(os.getenv("QDRANT_PORT", 6333))
        self.client = QdrantClient(host=host, port=port)
        self.collection_name = collection_name or qdrant_schema.collection_name()

qdrant_services = QdrantServices()

class RedisCacheServices:
    def __init__(self, db=0):
        self.client = create_redis_client(db=db)

redis_services = RedisCacheServices()

DEFAULT_LLM_MODEL = "Qwen/Qwen2.5-7B-Instruct-AWQ"


class LLMServices:
    def __init__(
        self,
        base_url: str | None = None,
        model_name: str | None = None,
    ):
        """
        Wrapper cho LLM chạy qua vLLM (API OpenAI-compatible).

        - base_url: URL OpenAI-compatible, mặc định = http://localhost:8000/v1
                    (thường gọi qua SSH tunnel tới máy thuê GPU)
        - model_name: tên model mà vLLM serve (LLM_MODEL_NAME),
                      mặc định: Qwen/Qwen2.5-7B-Instruct-AWQ
        """
        # Đọc từ env trước, nếu không có thì dùng default
        self.base_url = (base_url or os.getenv("LLM_BASE_URL", "http://localhost:8000/v1")).rstrip("/")
        self.model_name = model_name or os.getenv(
            "LLM_MODEL_NAME",
            DEFAULT_LLM_MODEL,
        )

        # vLLM không check thật api_key, nhưng OpenAI client bắt buộc có
        self.api_key = os.getenv("LLM_API_KEY", "dummy")

        # init_chat_model là helper của bạn, đang dùng provider="openai"
        # vì vLLM expose OpenAI-compatible API
        self.model = init_chat_model(
            model=self.model_name,
            model_provider="openai",
            base_url=self.base_url,
            api_key=self.api_key,
        )

    def generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> str:
        """
        Gọi model để sinh phản hồi (chat completion).
        """
        try:
            res = self.model.invoke(
                [
                    {
                        "role": "system",
                        "content": "Bạn là trợ lý AI tài chính thông minh, trả lời bằng tiếng Việt, giải thích dễ hiểu, ngắn gọn.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            # LangChain ChatModel có thể trả về Message object hoặc string
            if isinstance(res, str):
                return res
            return getattr(res, "content", str(res))
        except Exception as e:
            print(f"[LLM] Lỗi khi gọi model qua LangChain: {e}")
            return f"[Lỗi LLM từ server] {e}"



llm_services = LLMServices()

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
EMBEDDING_MAX_LENGTH = int(os.getenv("EMBEDDING_MAX_LENGTH", "512"))
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")


def _enabled(name: str) -> bool:
    """RERANKER_ENABLED / SENTIMENT_ENABLED = 0 để không nạp model (tiết kiệm RAM khi
    chạy trên CPU: backend không cần sentiment, ingestion không cần reranker)."""
    return os.getenv(name, "1") != "0"


def _default_device() -> str:
    return os.getenv("MODEL_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")


class EmbedderServices:
    """Dense: bge-m3 (đa ngôn ngữ, hiểu tiếng Việt, 1024 chiều, đã chuẩn hoá L2).
    Sparse: BM25 kiểu hash (sparse_encoder), Qdrant tự áp IDF."""

    def __init__(self, dense_model_name: str = EMBEDDING_MODEL, device=None,
                 max_length: int = EMBEDDING_MAX_LENGTH):
        self.device = device or _default_device()
        print(f"EmbedderServices: {dense_model_name} trên {self.device}")
        self.dense_model = SentenceTransformer(dense_model_name, device=self.device)
        self.dense_model.max_seq_length = max_length
        if self.device == "cuda":
            self.dense_model.half()
        self.dim = self.dense_model.get_sentence_embedding_dimension()

    def encode_dense(self, texts, batch_size: int = 16):
        if isinstance(texts, str):
            texts = [texts]
        vecs = self.dense_model.encode(
            list(texts),
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vecs.astype("float32").tolist()

    def encode_sparse_docs(self, texts):
        """Sparse vector cho doc khi ingest (trọng số TF kiểu BM25, index = hash token)."""
        if isinstance(texts, str):
            texts = [texts]
        return [sparse_encoder.encode_doc(t) for t in texts]

    def encode_sparse_query(self, texts):
        """Sparse vector cho query (trọng số 1.0; IDF do Qdrant tính)."""
        if isinstance(texts, str):
            texts = [texts]
        return [sparse_encoder.encode_query(t) for t in texts]


embedder_services = EmbedderServices()
qdrant_schema.ensure_collection(
    qdrant_services.client, qdrant_services.collection_name, embedder_services.dim
)

class RerankerServices:
    def __init__(self, model_name=RERANKER_MODEL, device=None, max_length: int = 512):
        self.model_name = model_name
        self.device = device or _default_device()
        print(f"RerankerServices: {model_name} trên {self.device}")
        self.model = CrossEncoder(model_name, device=self.device, max_length=max_length)

    def rerank(self, query: str, docs: list):
        """
            Sắp xếp lại danh sách tài liệu theo độ liên quan ngữ nghĩa (semantic relevance).
            Args:
                query: câu hỏi hoặc truy vấn của người dùng
                docs: list chứa text hoặc dict có key 'content'
            Returns:
                list đã rerank theo điểm số giảm dần
        """
        if not docs:
            return []
            
        # Nếu input là list[str]
        if isinstance(docs[0], str):
            pairs = [(query,d) for d in docs]
            scores = self.model.predict(pairs)
            return list(zip(docs, scores))
        # Nếu input là list[dict]
        pairs = [(query, d.get("content", "")) for d in docs]
        scores = self.model.predict(pairs)

        for i, s in enumerate(scores):
            docs[i]["rerank_score"] = float(s)
        docs.sort(key=lambda x: x["rerank_score"], reverse=True)
        return docs
reranker_services = RerankerServices() if _enabled("RERANKER_ENABLED") else None

class SentimentServices:
    """
    Chuẩn hoá output:
      - sentiment ∈ [-1..+1] = P(pos) - P(neg)
      - label ∈ {'neg','neu','pos'} theo argmax
    Model mặc định: cardiffnlp/twitter-xlm-roberta-base-sentiment (NEG/NEU/POS).
    Tự động fallback -> 'neu', 0.0 nếu lỗi hoặc input quá ngắn.
    """
    def __init__(self,
                 model_id: str = "cardiffnlp/twitter-xlm-roberta-base-sentiment",
                 device: str | None = None,
                 max_len: int = 1000):
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline

        self.model_id = model_id
        self.max_len = int(max_len)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.ready = False

        try:
            tok = AutoTokenizer.from_pretrained(model_id)
            mdl = AutoModelForSequenceClassification.from_pretrained(model_id)
            self.pipe = pipeline(
                "text-classification",
                model=mdl,
                tokenizer=tok,
                device=0 if self.device == "cuda" else -1,
                truncation=True,
                return_all_scores=True
            )
            # Chuẩn hoá nhãn từ config (LABEL_0/1/2 hoặc negative/neutral/positive)
            id2label = getattr(mdl.config, "id2label", None)
            if isinstance(id2label, dict) and len(id2label) >= 2:
                labset = {str(v).lower() for v in id2label.values()}
            else:
                labset = {"label_0", "label_1", "label_2"}

            self.has_neutral = any("neu" in x or "neutral" in x for x in labset)
            self.ready = True
        except Exception as e:
            print(f"[Sentiment] init failed: {e}")
            self.pipe = None

    @staticmethod
    def _pack_from_scores(scores: list[dict]) -> dict:
        """
        scores: list[{'label': 'NEGATIVE/NEUTRAL/POSITIVE' (hoặc LABEL_0/1/2), 'score': float}, ...]
        Trả về {'label','sentiment'} với label ∈ {'neg','neu','pos'}.
        """
        p = {"neg": 0.0, "neu": 0.0, "pos": 0.0}
        for s in scores:
            lab = s.get("label", "").lower()
            sc = float(s.get("score", 0.0))

            if any(k in lab for k in ("neg", "label_0", "negative")):
                p["neg"] = max(p["neg"], sc)
            elif any(k in lab for k in ("neu", "label_1", "neutral")):
                p["neu"] = max(p["neu"], sc)
            elif any(k in lab for k in ("pos", "label_2", "positive")):
                p["pos"] = max(p["pos"], sc)

        # nếu model nhị phân (không có neutral), dồn phần còn lại cho 'neu'=0
        # sentiment = P(pos) - P(neg)
        sentiment = float(p["pos"] - p["neg"])

        # chọn nhãn theo xác suất lớn nhất
        label = max(p.items(), key=lambda kv: kv[1])[0]
        return {"label": label, "sentiment": float(max(-1.0, min(1.0, sentiment)))}

    def analyze(self, title: str = "", summary: str = "", content: str = "") -> dict:
        """
        Dùng cho từng bài/chunk. Ưu tiên title+summary; rỗng thì fallback content.
        """
        if not self.ready:
            return {"label": "neu", "sentiment": 0.0}

        base = " ".join(t for t in [title or "", summary or ""] if t).strip()
        if not base:
            base = (content or "").strip()
        if len(base) < 10:
            return {"label": "neu", "sentiment": 0.0}

        text = base[: self.max_len]
        try:
            out = self.pipe(text)
            scores = out[0] if isinstance(out, list) and out and isinstance(out[0], list) else out
            return self._pack_from_scores(scores)
        except Exception as e:
            print(f"[Sentiment] predict error: {e}")
            return {"label": "neu", "sentiment": 0.0}

    def analyze_text(self, text: str) -> dict:
        """Phân tích trực tiếp 1 string."""
        return self.analyze("", "", text)

    def analyze_batch(self, items: list[dict]) -> list[dict]:
        """
        Batch API (nhanh hơn gọi từng cái).
        items: [{'title':..., 'summary':..., 'content':...}, ...]
        Trả về list [{'label','sentiment'}...], giữ nguyên thứ tự.
        """
        if not self.ready or not items:
            return [{"label": "neu", "sentiment": 0.0} for _ in (items or [])]

        texts = []
        for it in items:
            title = it.get("title", "") or ""
            summary = it.get("summary", "") or ""
            content = it.get("content", "") or ""
            base = " ".join(t for t in [title, summary] if t).strip() or content.strip()
            if len(base) < 10:
                base = ""
            texts.append(base[: self.max_len] if base else "")

        results = []
        try:
            outs = self.pipe(texts, truncation=True)
            for out in outs:
                if not out:
                    results.append({"label": "neu", "sentiment": 0.0})
                else:
                    results.append(self._pack_from_scores(out))
        except Exception as e:
            print(f"[Sentiment] batch error: {e}")
            results = [{"label": "neu", "sentiment": 0.0} for _ in texts]

        return results

try:
    sentiment_services = SentimentServices() if _enabled("SENTIMENT_ENABLED") else None
except Exception as _e:
    print("[Sentiment] global init failed:", _e)
    sentiment_services = None
