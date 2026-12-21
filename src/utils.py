import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

#grafik icin tema ayari
sns.set_theme(style="whitegrid")


def plot_top_categories(
    df, column, top_n=15, title="Top Categories", xlabel="Count"
):
  """
    Verilen sutundaki en cok tekrar eden ilk N kategoriyi yatay cubuk grafik olarak cizer
    """
  plt.figure(figsize=(11, 6))
  counts = df[column].value_counts().head(top_n)
  labels = [
      str(x)[:55] + "..." if len(str(x)) > 55 else str(x) for x in counts.index
  ]
  sns.barplot(
      x=counts.values, y=labels, hue=labels, palette="viridis", legend=False
  )
  plt.title(title, fontsize=13, fontweight="bold")
  plt.xlabel(xlabel, fontsize=11)
  plt.ylabel("")
  plt.tight_layout()
  plt.show()


def plot_text_length_distribution(
    df, column, title="Text Word Count Distribution"
):
  """
    Metinlerin kelime sayilarini hesaplar ve histogramini cizer.
    """
  plt.figure(figsize=(9, 5))
  word_counts = df[column].astype(str).apply(lambda x: len(x.split()))
  sns.histplot(word_counts, bins=30, kde=True, color="royalblue")
  plt.title(title, fontsize=13, fontweight="bold")
  plt.xlabel("Word Count", fontsize=11)
  plt.ylabel("Frequency", fontsize=11)
  plt.tight_layout()
  plt.show()


def apk(actual, predicted, k=25):
  """
    Tek bir satir icin Average Precision @ k (AP@25) hesaplar.
    """
  if actual in predicted[:k]:
    index = predicted[:k].index(actual)
    return 1.0 / (index + 1.0)
  return 0.0


def mapk(actual_list, predicted_list, k=25):
  """
    Tum tahminler icin Mean Average Precision @ k (MAP@25) ortalamasini hesaplar.
    """
  return float(np.mean([apk(a, p, k) for a, p in zip(actual_list, predicted_list)]))


def recall_at_k(actual_list, predicted_list, k=25):
  """
    Gercek MisconceptionId degerinin ilk k tahmin icinde bulunma oranini (Recall@k) hesaplar.
    """
  hits = [1.0 if a in p[:k] else 0.0 for a, p in zip(actual_list, predicted_list)]
  return float(np.mean(hits))


def evaluate_predictions(actual_list, predicted_list, k=25):
  """
    Bir modelin tahminleri icin MAP@25 ve Recall@1, @5, @25 metriklerini sozluk olarak dondurur.
    """
  return {
      "MAP@25": round(mapk(actual_list, predicted_list, k=k), 4),
      "Recall@1": round(recall_at_k(actual_list, predicted_list, k=1), 4),
      "Recall@5": round(recall_at_k(actual_list, predicted_list, k=5), 4),
      "Recall@25": round(recall_at_k(actual_list, predicted_list, k=k), 4),
  }


def plot_model_comparison(
    results_df,
    model_col="Model",
    score_col="Validation MAP@25",
    title="Model Performance Comparison (Validation MAP@25)",
):
  """
    Modellerin dogrulama skorlarini yatay cubuk grafik uzerinde deger etiketleriyle karsilastirir.
    """
  plot_df = results_df.sort_values(by=score_col, ascending=True)
  plt.figure(figsize=(10, 5))
  ax = sns.barplot(
      data=plot_df,
      x=score_col,
      y=model_col,
      hue=model_col,
      palette="viridis",
      legend=False,
  )

  max_val = plot_df[score_col].max()
  plt.xlim(0, max_val * 1.18 if max_val > 0 else 1.0)

  for p in ax.patches:
    width = p.get_width()
    ax.annotate(
        f"{width:.4f}",
        (width + (max_val * 0.015), p.get_y() + p.get_height() / 2),
        va="center",
        fontsize=10,
        fontweight="bold",
    )

  plt.title(title, fontsize=13, fontweight="bold")
  plt.xlabel(score_col, fontsize=11)
  plt.ylabel("")
  plt.tight_layout()
  plt.show()


def get_error_analysis_samples(
    val_df, predicted_list, mapping_df, n_samples=5, only_missed_top25=True
):
  """
    Hata analizi icin modelin yanlis tahmin ettigi ornekleri tablo olarak hazirlar.
    """
  id_to_name = dict(
      zip(mapping_df["MisconceptionId"], mapping_df["MisconceptionName"])
  )
  rows = []

  for (_, row), preds in zip(val_df.iterrows(), predicted_list):
    true_id = int(row["MisconceptionId"])
    top1_id = int(preds[0]) if len(preds) > 0 else -1
    in_top25 = true_id in preds[:25]
    true_rank = preds[:25].index(true_id) + 1 if in_top25 else -1

    if only_missed_top25 and in_top25:
      continue
    if not only_missed_top25 and true_id == top1_id:
      continue

    rows.append({
        "QuestionId_Answer": row["QuestionId_Answer"],
        "SubjectName": row["SubjectName"],
        "DistractorText": str(row["DistractorText"])[:60],
        "True Misconception": id_to_name.get(true_id, str(true_id)),
        "Top-1 Prediction": id_to_name.get(top1_id, str(top1_id)),
        "True Rank": true_rank if true_rank != -1 else "Not in Top 25",
    })

    if len(rows) >= n_samples:
      break

  return pd.DataFrame(rows)
