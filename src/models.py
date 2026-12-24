import random
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class MostFrequentBaseline:
  """
    Assignment 1 Baseline 0: Egitim setinde en sik gecen ilk k MisconceptionId degerini tahmin eder.
    """

  def __init__(self, k=25):
    self.k = k
    self.top_k_ids = []

  def fit(self, train_df, target_col="MisconceptionId"):
    self.top_k_ids = (
        train_df[target_col].value_counts().head(self.k).index.tolist()
    )
    return self

  def predict(self, df):
    return [self.top_k_ids for _ in range(len(df))]


class TextSimilarityBaseline:
  """
    Assignment 1 Baseline 1 ve 2: CountVectorizer veya TF IDF ile kosinus benzerligi hesaplar.
    """

  def __init__(self, method="tfidf", k=25, text_col=None):
    self.method = method
    self.k = k
    self.text_col = text_col
    if method == "tfidf":
      self.vectorizer = TfidfVectorizer(
          stop_words="english", ngram_range=(1, 2)
      )
    else:
      self.vectorizer = CountVectorizer(
          stop_words="english", ngram_range=(1, 2)
      )
    self.misconception_vectors = None
    self.misconception_ids = None

  def _prepare_text(self, df):
    if self.text_col and self.text_col in df.columns:
      return df[self.text_col].fillna("").astype(str)
    if "full_text" in df.columns:
      return df["full_text"].fillna("").astype(str)
    cols = [
        c
        for c in [
            "SubjectName",
            "ConstructName",
            "QuestionText",
            "DistractorText",
        ]
        if c in df.columns
    ]
    return df[cols].fillna("").astype(str).agg(" ".join, axis=1)

  def fit(self, mapping_df):
    self.misconception_ids = mapping_df["MisconceptionId"].to_numpy()
    texts = mapping_df["MisconceptionName"].fillna("").astype(str)
    self.misconception_vectors = self.vectorizer.fit_transform(texts)
    return self

  def predict_scores(self, df):
    query_texts = self._prepare_text(df)
    query_vectors = self.vectorizer.transform(query_texts)
    return cosine_similarity(query_vectors, self.misconception_vectors)

  def predict(self, df):
    sim_matrix = self.predict_scores(df)
    top_k_indices = np.argsort(-sim_matrix, axis=1)[:, : self.k]
    return self.misconception_ids[top_k_indices].tolist()


class DenseRetrievalModel:
  """
    Assignment 2 Model 1: Pre-trained Sentence-Transformer (Bi-Encoder) kullanarak
    soru/celdirici metinleri ile kavram yanilgilari arasindaki anlamsal benzerligi hesaplar.
    """

  def __init__(
      self,
      model_name="BAAI/bge-small-en-v1.5",
      k=25,
      text_col="clean_full_text",
      query_prefix="",
      batch_size=64,
      max_seq_length=256,
      device=None,
  ):
    self.model_name = model_name
    self.k = k
    self.text_col = text_col
    self.query_prefix = query_prefix
    self.batch_size = batch_size
    self.max_seq_length = max_seq_length
    self.device = device
    self.model = None
    self.misconception_embeddings = None
    self.misconception_ids = None

  def _load_model(self):
    import torch
    from sentence_transformers import SentenceTransformer

    if self.device is None:
      self.device = "cuda" if torch.cuda.is_available() else "cpu"

    if self.model is None:
      self.model = SentenceTransformer(self.model_name, device=self.device)
      self.model.max_seq_length = self.max_seq_length

  def _prepare_text(self, df):
    if self.text_col in df.columns:
      texts = df[self.text_col].fillna("").astype(str).tolist()
    elif "full_text" in df.columns:
      texts = df["full_text"].fillna("").astype(str).tolist()
    else:
      cols = [
          c
          for c in [
              "SubjectName",
              "ConstructName",
              "QuestionText",
              "DistractorText",
          ]
          if c in df.columns
      ]
      texts = df[cols].fillna("").astype(str).agg(" ".join, axis=1).tolist()

    if self.query_prefix:
      return [self.query_prefix + t for t in texts]
    return texts

  def fit(self, mapping_df):
    self._load_model()
    self.misconception_ids = mapping_df["MisconceptionId"].to_numpy()
    texts = mapping_df["MisconceptionName"].fillna("").astype(str).tolist()
    self.misconception_embeddings = self.model.encode(
        texts,
        batch_size=self.batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    return self

  def predict_scores(self, df):
    query_texts = self._prepare_text(df)
    query_embeddings = self.model.encode(
        query_texts,
        batch_size=self.batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    # Normalize edilmis vektorlerde matris carpimi kosinus benzerligini verir
    return np.matmul(query_embeddings, self.misconception_embeddings.T)

  def predict(self, df):
    sim_matrix = self.predict_scores(df)
    top_k_indices = np.argsort(-sim_matrix, axis=1)[:, : self.k]
    return self.misconception_ids[top_k_indices].tolist()


class FineTunedBiEncoderModel(DenseRetrievalModel):
  """
    Assignment 2 Model 2: Pre-trained Bi-Encoder modelini egitim setindeki (soru, dogru kavram yanilgisi)
    ciftleriyle InfoNCE (Multiple Negatives Ranking) kayip fonksiyonu kullanarak fine-tune eder.
    """

  def __init__(
      self,
      model_name="BAAI/bge-small-en-v1.5",
      k=25,
      text_col="clean_full_text",
      query_prefix="",
      batch_size=64,
      train_batch_size=32,
      epochs=3,
      lr=2e-5,
      scale=20.0,
      max_seq_length=256,
      seed=42,
      device=None,
  ):
    super().__init__(
        model_name=model_name,
        k=k,
        text_col=text_col,
        query_prefix=query_prefix,
        batch_size=batch_size,
        max_seq_length=max_seq_length,
        device=device,
    )
    self.train_batch_size = train_batch_size
    self.epochs = epochs
    self.lr = lr
    self.scale = scale
    self.seed = seed
    self.training_history_ = []

  def fit(self, train_df, mapping_df):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    random.seed(self.seed)
    np.random.seed(self.seed)
    torch.manual_seed(self.seed)
    if torch.cuda.is_available():
      torch.cuda.manual_seed_all(self.seed)

    self._load_model()
    print(
        f"Fine-tuning {self.model_name} on {self.device} for {self.epochs}"
        " epochs..."
    )

    id_to_name = dict(
        zip(mapping_df["MisconceptionId"], mapping_df["MisconceptionName"])
    )
    queries = self._prepare_text(train_df)
    target_ids = train_df["MisconceptionId"].astype(int).tolist()

    pairs = [
        (q, str(id_to_name[tid]))
        for q, tid in zip(queries, target_ids)
        if tid in id_to_name and pd.notna(id_to_name[tid])
    ]

    optimizer = torch.optim.AdamW(
        self.model.parameters(), lr=self.lr, weight_decay=0.01
    )
    total_steps = max(
        1, (len(pairs) // self.train_batch_size) * self.epochs
    )
    warmup_steps = max(1, int(total_steps * 0.1))

    def lr_lambda(current_step):
      if current_step < warmup_steps:
        return float(current_step + 1) / float(warmup_steps)
      progress = float(current_step - warmup_steps) / float(
          max(1, total_steps - warmup_steps)
      )
      return max(0.0, 1.0 - progress)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    criterion = nn.CrossEntropyLoss()
    self.training_history_ = []

    for epoch in range(self.epochs):
      self.model.train()
      rng = random.Random(self.seed + epoch)
      rng.shuffle(pairs)
      epoch_loss = 0.0
      num_batches = 0

      for i in range(0, len(pairs), self.train_batch_size):
        batch = pairs[i : i + self.train_batch_size]
        if len(batch) < 2:
          continue

        q_texts = [p[0] for p in batch]
        p_texts = [p[1] for p in batch]

        q_features = self.model.tokenizer(q_texts, padding=True, truncation=True, max_length=self.max_seq_length, return_tensors="pt")
        p_features = self.model.tokenizer(p_texts, padding=True, truncation=True, max_length=self.max_seq_length, return_tensors="pt")
        q_features = {k: v.to(self.device) for k, v in q_features.items() if isinstance(v, torch.Tensor)}
        p_features = {k: v.to(self.device) for k, v in p_features.items() if isinstance(v, torch.Tensor)}
    
        optimizer.zero_grad()
        q_emb = F.normalize(
            self.model(q_features)["sentence_embedding"], p=2, dim=1
        )
        p_emb = F.normalize(
            self.model(p_features)["sentence_embedding"], p=2, dim=1
        )

        # In-batch negatives contrastive loss (InfoNCE)
        scores = torch.matmul(q_emb, p_emb.T) * self.scale
        labels = torch.arange(scores.size(0), device=self.device)
        loss = criterion(scores, labels)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        epoch_loss += loss.item()
        num_batches += 1

      avg_loss = epoch_loss / max(1, num_batches)
      self.training_history_.append(round(avg_loss, 4))
      print(f"Epoch {epoch + 1}/{self.epochs} - Avg Loss: {avg_loss:.4f}")

    self.model.eval()
    # Fine-tune edilmis modelle tum kavram yanilgisi tanimlarini yeniden kodla
    super().fit(mapping_df)
    return self


class HybridRetrievalModel:
  """
    Assignment 2 Model 3: Dense (Bi-Encoder) ve Lexical (TF-IDF) benzerlik skorlarini
    satir bazinda normalize ederek agirlikli (alpha) olarak birlestirir.
    """

  def __init__(self, dense_model, tfidf_model, alpha=0.80, k=25):
    self.dense_model = dense_model
    self.tfidf_model = tfidf_model
    self.alpha = alpha
    self.k = k

  @staticmethod
  def _minmax_normalize_rows(matrix):
    row_min = matrix.min(axis=1, keepdims=True)
    row_max = matrix.max(axis=1, keepdims=True)
    denom = np.where((row_max - row_min) > 1e-8, row_max - row_min, 1.0)
    return (matrix - row_min) / denom

  def predict_from_scores(
      self, dense_scores, tfidf_scores, misconception_ids, alpha=None
  ):
    w = self.alpha if alpha is None else alpha
    dense_norm = self._minmax_normalize_rows(dense_scores)
    tfidf_norm = self._minmax_normalize_rows(tfidf_scores)
    combined = w * dense_norm + (1.0 - w) * tfidf_norm
    top_k_indices = np.argsort(-combined, axis=1)[:, : self.k]
    return misconception_ids[top_k_indices].tolist()

  def predict(self, df, alpha=None):
    assert np.array_equal(
        self.dense_model.misconception_ids, self.tfidf_model.misconception_ids
    ), "MisconceptionId ordering mismatch between dense and tfidf models."
    dense_scores = self.dense_model.predict_scores(df)
    tfidf_scores = self.tfidf_model.predict_scores(df)
    return self.predict_from_scores(
        dense_scores,
        tfidf_scores,
        self.dense_model.misconception_ids,
        alpha=alpha,
    )
