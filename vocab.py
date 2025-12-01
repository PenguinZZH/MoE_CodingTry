import json


def build_vocab(file_path):
    """构建词汇表;
    注意: ，词表需要拼接三个特殊Token，用于表示特殊意义： pad 占位、unk 未知、sep 结束
    """
    # 读取所有文本
    texts = []
    with open(file_path, 'r', encoding='utf-8') as r:
        for line in r:
            if not line:
                continue
            line = json.loads(line)
            question = line["question"]
            answer = line["answer"]
            texts.append(question)
            texts.append(answer)
    # 拆分 Token
    words = set()
    for t in texts:
        if not t:
            continue
        for word in t.strip():
            words.add(word)
    words = list(words)
    words.sort()    # 排序(数字从小到大、字符串按字母从小到大);  原地修改列表，而不会返回一个新列表;
    # 特殊Token
    # pad 占位符; unk 未知字符; sep 句子结束符;
    word2id = {"<pad>": 0, "<unk>": 1, "<sep>": 2}
    # 构建词表
    word2id.update({word:i+len(word2id) for i, word in enumerate(words)})
    id2word = list(word2id.keys())
    vocab = {"word2id": word2id, "id2word": id2word}
    vocab = json.dumps(vocab, ensure_ascii=False)
    with open(rf'E:\Jupyter_notebook\学习\MoE\data\vocab.json', 'w', encoding='utf-8') as w:
        w.write(vocab)
    print(f"finish. words: {len(id2word)}")

if __name__ == "__main__":
    build_vocab(rf'E:\Jupyter_notebook\学习\MoE\data\train.jsonl')
