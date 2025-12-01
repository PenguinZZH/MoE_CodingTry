from torch.utils.data import Dataset
import torch
import json
import numpy as np


# 构建Dataset
class QADataset(Dataset):
    def __init__(self, data_path, tokenizer, max_length) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.data = []

        if data_path:
            with open(data_path, "r", encoding='utf-8') as f:
                for line in f:
                    if not line or line == '':
                        continue
                    json_line = json.loads(line)
                    question = json_line["question"]
                    answer = json_line["answer"]
                    self.data.append({
                        "question":question,
                        "answer":answer
                    })
        print(f"data load, size:{len(self.data)}")

    def preprocess(self, question, answer):
        """把'问题+答案'用 tokenizer 编码成模型需要的 input_ids、attention_mask，并根据自回归训练（语言模型训练）方式构造 labels，即把同一个序列做一个'右移一位'的标签。
        """
        encode, att_mask = self.tokenizer.encode(question, answer, max_length=self.max_length, pad_to_max_length=True)
        input_ids = encode[:-1]     # 从开始一直取到最后一个元素(不包含最后一个元素), 如果没有填充pad的话，最后一个元素就是句子结束符EOS
        att_mask = att_mask[:-1]    # 注意力掩码
        labels = encode[1:]         # 获取"右移一位"的标签序列, 训练目标就是：在看到 x0..x_{t-1} 后，预测 x_t
        return input_ids, att_mask, labels
    
    def __getitem__(self, index):
        """给一个索引index，如何返回一条样本"""
        item_data = self.data[index]
        inputs_ids, att_mask, labels = self.preprocess(**item_data)
        # torch.LongTensor(...): 把numpy数组转换为Pytorch的Long类型张量(int64)
        return {
            "input_ids": torch.LongTensor(np.array(inputs_ids)),
            "attention_mask": torch.LongTensor(np.array(att_mask)),
            "labels": torch.longTensor(np.array(labels))
        }
    
    def __len__(self):
        """返回数据集中的样本总数量"""
        return len(self.data)










