import os
import re
import numpy as np
import pandas as pd


def load_datasets(data_dir="."):
  """
    4 ana CSV dosyasini okur
    """
  train_df = pd.read_csv(os.path.join(data_dir, "train.csv"))
  test_df = pd.read_csv(os.path.join(data_dir, "test.csv"))
  mapping_df = pd.read_csv(os.path.join(data_dir, "misconception_mapping.csv"))
  sub_df = pd.read_csv(os.path.join(data_dir, "sample_submission.csv"))
  return train_df, test_df, mapping_df, sub_df


def get_missing_summary(df):
  """
    Veri setindeki eksik (NaN) degerlerin sayisini ve yuzdesini hesaplar
    """
  missing_count = df.isnull().sum()
  missing_pct = (missing_count / len(df)) * 100
  summary = pd.DataFrame({
      "Missing Count": missing_count,
      "Missing Percentage (%)": missing_pct.round(2),
  })
  return summary[summary["Missing Count"] > 0].sort_values(
      by="Missing Count", ascending=False
  )


def clean_math_text(text):
  """
    Matematik sorularindaki gereksiz LaTeX sinirlayicilarini ve fazla bosluklari temizler,
    ancak matematiksel ifadeleri ve sayilari korur
    """
  if pd.isna(text):
    return ""
  text = str(text)
  # LaTeX acma/kapama bloklarini temizle
  text = re.sub(r"\\[\(\)\[\]]", " ", text)
  # Satir sonlarini ve fazla bosluklari tek bosluga cevir
  text = re.sub(r"\s+", " ", text)
  return text.strip()


def convert_wide_to_long(df, is_train=True):
  """
    Her soruda dogru olmayan 3 sikki ayri satirlara donusturup model icin full_text olusturur
    """
  records = []
  options = ["A", "B", "C", "D"]

  for _, row in df.iterrows():
    q_id = row["QuestionId"]
    correct_opt = row["CorrectAnswer"]
    correct_text = str(row[f"Answer{correct_opt}Text"])

    for opt in options:
      if opt == correct_opt:
        continue

      ans_text = str(row[f"Answer{opt}Text"])
      full_text = (
          f"Subject: {row['SubjectName']} | "
          f"Construct: {row['ConstructName']} | "
          f"Question: {row['QuestionText']} | "
          f"Correct Answer: {correct_text} | "
          f"Incorrect Answer ({opt}): {ans_text}"
      )

      item = {
          "QuestionId_Answer": f"{q_id}_{opt}",
          "QuestionId": q_id,
          "ConstructId": row["ConstructId"],
          "ConstructName": row["ConstructName"],
          "SubjectId": row["SubjectId"],
          "SubjectName": row["SubjectName"],
          "QuestionText": row["QuestionText"],
          "CorrectAnswer": correct_opt,
          "CorrectAnswerText": correct_text,
          "DistractorOption": opt,
          "DistractorText": ans_text,
          "full_text": full_text,
      }

      if is_train:
        item["MisconceptionId"] = row[f"Misconception{opt}Id"]

      records.append(item)

  return pd.DataFrame(records)


def add_cleaned_text_column(df, include_correct=True):
  """
    Anlamsal embedding modelleri (Bi-Encoder) icin temizlenmis ve yapilandirilmis
    bir sorgu metni (clean_full_text) sutunu olusturur
    """
  df = df.copy()
  queries = []

  for _, row in df.iterrows():
    subj = clean_math_text(row["SubjectName"])
    const = clean_math_text(row["ConstructName"])
    q_txt = clean_math_text(row["QuestionText"])
    corr = clean_math_text(row["CorrectAnswerText"])
    dist = clean_math_text(row["DistractorText"])

    if include_correct:
      query = (
          f"Math Subject: {subj}. "
          f"Concept: {const}. "
          f"Question: {q_txt}. "
          f"Correct Answer: {corr}. "
          f"Wrong Distractor Answer: {dist}."
      )
    else:
      query = (
          f"Math Subject: {subj}. "
          f"Concept: {const}. "
          f"Question: {q_txt}. "
          f"Wrong Distractor Answer: {dist}."
      )
    queries.append(query)

  df["clean_full_text"] = queries
  return df
