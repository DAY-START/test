# 屏蔽所有警告，界面干净
import warnings
warnings.filterwarnings("ignore")
import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import json
import pandas as pd
import numpy as np
import torch
torch.set_num_threads(4)
torch.set_num_interop_threads(4)

from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModel

# =====================路径固定=====================
INPUT_CORPUS = r"D:\study\test1\dict_updated_corpus.jsonl"
MODEL_NAME = "yiyanghkust/finbert-tone"
OUT_DAILY_CSV = r"D:\study\test1\finbert_raw_daily_all.csv"
OUT_MONTH_CSV = r"D:\study\test1\finbert_raw_month_gcs.csv"
OUT_MONTH_CLS = r"D:\study\test1\finbert_cls_month_mean.npy"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"推理硬件设备：{device}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
sent_model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).to(device)
vec_model = AutoModel.from_pretrained(MODEL_NAME).to(device)

sent_model.eval()
vec_model.eval()
for param in sent_model.parameters():
    param.requires_grad = False
for param in vec_model.parameters():
    param.requires_grad = False

BATCH_SIZE = 1
MAX_LEN = 512

daily_records = []
batch_text = []
batch_date = []

with open(INPUT_CORPUS, "r", encoding="utf-8-sig") as f_read:
    for line_num, line in enumerate(f_read):
        print(f"正在读取第{line_num}行文本")
        line = line.strip()
        if not line:
            continue
        data_json = json.loads(line)
        news_date = data_json["date"]
        full_raw_text = data_json["title"] + " " + data_json["content"]
        batch_text.append(full_raw_text)
        batch_date.append(news_date)

        if len(batch_text) >= BATCH_SIZE:
            with torch.no_grad():
                encode_res = tokenizer(
                    batch_text,
                    padding="longest",
                    truncation="longest_first",
                    max_length=MAX_LEN,
                    return_tensors="pt"
                ).to(device)
                sent_logits = sent_model(**encode_res).logits
                sent_prob = torch.softmax(sent_logits, dim=1).cpu().numpy()
                prob_neu = sent_prob[:, 0]
                prob_pos = sent_prob[:, 1]
                prob_neg = sent_prob[:, 2]
                vec_out = vec_model(**encode_res)
                cls_emb = vec_out.last_hidden_state[:, 0, :].cpu().numpy()

            for idx, d in enumerate(batch_date):
                gcs_val = float(prob_pos[idx] - prob_neg[idx])
                daily_records.append({
                    "date": d,
                    "prob_neutral": float(prob_neu[idx]),
                    "prob_positive": float(prob_pos[idx]),
                    "prob_negative": float(prob_neg[idx]),
                    "gcs_finbert": gcs_val,
                    "cls_vector": cls_emb[idx].tolist()
                })
            batch_text.clear()
            batch_date.clear()
            cls_emb = None
            sent_prob = None

        if (line_num + 1) % 500 == 0:
            print(f"✅ 累计已完成新闻行数：{line_num+1}")

if len(batch_text) > 0:
    with torch.no_grad():
        encode_res = tokenizer(
            batch_text,
            padding="longest",
            truncation="longest_first",
            max_length=MAX_LEN,
            return_tensors="pt"
        ).to(device)
        sent_logits = sent_model(**encode_res).logits
        sent_prob = torch.softmax(sent_logits, dim=1).cpu().numpy()
        prob_neu = sent_prob[:, 0]
        prob_pos = sent_prob[:, 1]
        prob_neg = sent_prob[:, 2]
        vec_out = vec_model(**encode_res)
        cls_emb = vec_out.last_hidden_state[:, 0, :].cpu().numpy()
    for idx, d in enumerate(batch_date):
        gcs_val = float(prob_pos[idx] - prob_neg[idx])
        daily_records.append({
            "date": d,
            "prob_neutral": float(prob_neu[idx]),
            "prob_positive": float(prob_pos[idx]),
            "prob_negative": float(prob_neg[idx]),
            "gcs_finbert": gcs_val,
            "cls_vector": cls_emb[idx].tolist()
        })

df_daily = pd.DataFrame(daily_records)
df_daily["date"] = pd.to_datetime(df_daily["date"])
start_dt = pd.to_datetime("2018-01-01")
end_dt = pd.to_datetime("2023-12-31")
df_daily = df_daily[(df_daily["date"] >= start_dt) & (df_daily["date"] <= end_dt)]
df_daily.to_csv(OUT_DAILY_CSV, index=False, encoding="utf-8-sig")
print(f"\n✅ 日度FinBERT全量文件已保存：{OUT_DAILY_CSV}")

df_daily["month"] = df_daily["date"].dt.to_period("M")
df_month_sent = df_daily.groupby("month").agg(
    
    gcs_finbert_mean=("gcs_finbert", "mean"),
    avg_pos=("prob_positive", "mean"),
    avg_neg=("prob_negative", "mean"),
    valid_news_count=("gcs_finbert", "count")
).reset_index()
df_month_sent["month"] = df_month_sent["month"].dt.to_timestamp()
df_month_sent = df_month_sent.sort_values("month").reset_index(drop=True)
df_month_sent.to_csv(OUT_MONTH_CSV, index=False, encoding="utf-8-sig")
print(f"✅ 月度聚合GCS指数文件已保存：{OUT_MONTH_CSV}")

month_cls_dict = {}
for m, group in df_daily.groupby("month"):
    vec_arr = np.array([eval(i) for i in group["cls_vector"]])
    month_cls_dict[m] = np.mean(vec_arr, axis=0)
np.save(OUT_MONTH_CLS, month_cls_dict)
print(f"✅ 月度CLS语义向量已保存：{OUT_MONTH_CLS}")

print("\n========= FinBERT推理全部执行完毕 =========")
print("优化：CPU线程锁定、权重冻结、BATCH=1、每500行打印进度")
print("约束：无分词、不去停用词、时间2018-2023")
