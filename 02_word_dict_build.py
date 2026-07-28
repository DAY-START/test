import json
import re
from collections import defaultdict

# ===================== 路径配置 =====================
INPUT_CLEAN = r"D:\study\test1\clean_corpus_2018_2023.jsonl"
OUT_DICT = r"D:\study\test1\domain_dict_full.txt"
OUT_NEW_WORDS = r"D:\study\test1\new_mining_words.txt"
OUT_DICT_CORPUS = r"D:\study\test1\dict_updated_corpus.jsonl"

# 1. 基础分层人工词典（词典1.0基础）
base_gpu = ["H100", "A100", "B200", "GPU集群", "AI服务器", "智算中心", "训练算力", "推理卡", "算力租赁"]
base_cpu = ["Xeon", "至强", "CPU云", "通用算力", "传统服务器", "x86服务器"]
base_substitute = ["替代", "订单转移", "业务迁移", "份额挤压", "抢单", "砍单", "产能置换"]
base_sentiment = ["紧缺", "缺货", "爆发", "过剩", "降价", "涨价", "供不应求"]

all_base_words = base_gpu + base_cpu + base_sentiment + base_substitute

# 黑名单放在全局，函数可直接访问
black_list = {"一一", "——", "---", "--", "、、", "··"}
clean_pattern = re.compile(r"[0-9a-zA-Z]{1,2}|[^\u4e00a-zA-Z0-9\s]")

def extract_candidate_words(text, min_len=2):
    """从文本提取候选行业词汇，过滤短字符、纯数字、黑名单无效词"""
    # 源头直接清除中文破折号，避免被切分为“一一”
    text = text.replace("——", " ")
    raw_text = clean_pattern.sub(" ", text)
    word_pool = re.split(r"\s+", raw_text.strip())
    candidate = set()
    for w in word_pool:
        if len(w) >= min_len and not w.isdigit() and w not in black_list:
            candidate.add(w)
    return candidate

# 3. 统计词汇频次，挖掘高频率行业新词
word_freq = defaultdict(int)
valid_line = 0
error_line = 0

print("正在读取清洗后语料，统计词汇频次……")
with open(INPUT_CLEAN, "r", encoding="utf-8") as fr:
    for line in fr:
        line = line.strip()
        if not line:
            continue
        try:
            data = json.loads(line)
            text = data["raw_text"]
            words = extract_candidate_words(text)
            for w in words:
                word_freq[w] += 1
            valid_line += 1
        except:
            error_line += 1

# 4. 筛选高频新词：频次≥15，且不在基础词典内
min_freq_threshold = 15
mining_new_words = []
for word, freq in word_freq.items():
    if freq >= min_freq_threshold and word not in all_base_words:
        mining_new_words.append((word, freq))
# 按频次从高到低排序
mining_new_words.sort(key=lambda x: x[1], reverse=True)

# 5. 输出自动挖掘新词到文本
with open(OUT_NEW_WORDS, "w", encoding="utf-8") as fw:
    fw.write("自动挖掘行业新词（词频）\n")
    fw.write("-" * 40 + "\n")
    for word, freq in mining_new_words:
        fw.write(f"{word}  :  {freq}\n")

# 6. 合并基础词典+挖掘新词，生成分层完整词典
mining_word_only = [word for word, freq in mining_new_words]
full_gpu = list(set(base_gpu + [w for w in mining_word_only if "GPU" in w or "算力" in w or "大模型" in w]))
full_cpu = list(set(base_cpu + [w for w in mining_word_only if "CPU" in w or "至强" in w or "通用云" in w]))
full_substitute = list(set(base_substitute + [w for w in mining_word_only if "转移" in w or "挤压" in w or "置换" in w]))
full_sentiment = list(set(base_sentiment + [w for w in mining_word_only if "涨价" in w or "紧缺" in w or "过剩" in w]))

# 写入分层完整词典
with open(OUT_DICT, "w", encoding="utf-8") as fw:
    fw.write("===== 分层算力完整领域词典（词典2.0）=====\n\n")
    fw.write("【1 GPU赛道词汇】\n")
    fw.write("、".join(full_gpu) + "\n\n")
    fw.write("【2 传统CPU赛道词汇】\n")
    fw.write("、".join(full_cpu) + "\n\n")
    fw.write("【3 替代竞争关系词汇】\n")
    fw.write("、".join(full_substitute) + "\n\n")
    fw.write("【4 行业供需情感词汇】\n")
    fw.write("、".join(full_sentiment) + "\n\n")
    fw.write(f"自动挖掘新增新词数量：{len(mining_word_only)} 个\n")
    fw.write(f"新词最低出现频次阈值：{min_freq_threshold}\n")

# 7. 输出绑定词典信息的中间语料
with open(INPUT_CLEAN, "r", encoding="utf-8") as fr, open(OUT_DICT_CORPUS, "w", encoding="utf-8") as fw:
    for line in fr:
        line = line.strip()
        if not line:
            continue
        try:
            data = json.loads(line)
            data["domain_dict_version"] = "Dict2.0"
            data["word_freq_threshold"] = min_freq_threshold
            data["auto_mining_new_words"] = mining_word_only
            fw.write(json.dumps(data, ensure_ascii=False) + "\n")
        except:
            continue

# 控制台输出运行结果
print("==================== 词典构建完成 ====================")
print(f"成功读取新闻行数：{valid_line} 条，解析失败：{error_line} 条")
print(f"自动挖掘高频新词（频次≥{min_freq_threshold}）共：{len(mining_word_only)} 个")
print(f"分层完整词典保存路径：{OUT_DICT}")
print(f"新词挖掘清单保存路径：{OUT_NEW_WORDS}")
print(f"绑定2.0词典信息的中间语料：{OUT_DICT_CORPUS}")
print("提示：打开new_mining_words.txt人工筛选无效新词，删除无行业意义词汇后，再导入分词工具使用")