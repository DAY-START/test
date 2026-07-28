import json
import re

# 原始数据集路径
INPUT_PATH = r"D:\study\test1\news_dataset_2018_to_2023.jsonl"
# 清洗后标准语料输出
OUTPUT_CLEAN = r"D:\study\test1\clean_corpus_2018_2023.jsonl"

# 过滤规则：股票行情黑名单（规避反向因果）
stock_black = {"股价","涨停","跌停","市值","基金","大盘","沪指","估值","涨幅","龙虎榜"}
stock_pattern = re.compile("|".join(stock_black))
# HTML标签清洗
html_pattern = re.compile(r"<.*?>")

valid_count = 0
error_count = 0

with open(INPUT_PATH, "r", encoding="utf-8") as fr, open(OUTPUT_CLEAN, "w", encoding="utf-8") as fw:
    for line in fr:
        line = line.strip()
        if not line:
            continue
        try:
            data = json.loads(line)
            title = str(data["title"])
            content = str(data["content"])
            full_text = title + content
            # 过滤1：包含股市行情文本直接丢弃
            if stock_pattern.search(full_text):
                continue
            # 过滤2：去除HTML标签
            clean_content = html_pattern.sub("", content)
            clean_title = html_pattern.sub("", title)
            # 过滤3：总字数低于200剔除
            total_len = len(clean_title + clean_content)
            if total_len < 200:
                continue
            # 重写标准化文本
            new_item = {
                "id": data["id"],
                "date": data["date"],
                "title": clean_title,
                "content": clean_content,
                "raw_text": clean_title + " " + clean_content
            }
            fw.write(json.dumps(new_item, ensure_ascii=False) + "\n")
            valid_count += 1
        except Exception as e:
            error_count += 1

print(f"清洗完成，有效新闻：{valid_count} 条，解析失败行：{error_count}")
print(f"清洗后语料保存路径：{OUTPUT_CLEAN}")