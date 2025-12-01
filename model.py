"""Build Basic-GPT Model"""
import numpy as np
import torch
import torch.nn as nn

# 点积注意力模块
class ScaledDotProductAttention(nn.Module):
    """点积注意力模块: 能够进行注意力计算"""
    def __init__(self, d_k):
        super(ScaledDotProductAttention, self).__init__()
        self.d_k = d_k

    def forward(self, q, k, v, attention_mask):
        """
        Args:
            q: [batch_size, n_heads, len_q, d_k]    [batch_size, 注意力头数, Query序列长度, 每个头的向量维度]
            k: [batch_size, n_heads, len_k, d_k]
            v: [batch_size, n_heads, len_v, d_v]
            attn_mask: [batch_size, n_heads, seq_len, seq_len];  注意力掩码，遮盖未来tokens
        Return:
            context: [batch_size, n_heads, len_q, d_v]  注意力输出
            attn: [batch_size, n_heads, len_q, len_k]   注意力权重
        """
        # 计算(QK^T)/√dimension, 维度为[batch_size, n_heads, len_q, len_q]
        scores = torch.matmul(q, k.transpose(-1, -2)) / np.sqrt(self.d_k)
        # 自回归模型 掩码
        scores.masked_fill_(attention_mask, -1e9)
        attn = nn.Softmax(dim=-1)(scores)   # 对scores的最后一维进行softmax，得到'注意力权重矩阵'(注意力权重)
        # 注意力后的大小：[batch_size, n_heads, len_q, d_v]
        context = torch.matmul(attn, v)     # 注意力输出(加权输出)
        return context, attn



# 多头注意力层搭建
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, d_k, d_v):
        super(MultiHeadAttention, self).__init__()
        self.d_model = d_model  # 隐藏层维度
        self.n_heads = n_heads
        self.d_k = d_k
        self.d_v = d_v
        self.w_q = nn.Linear(d_model, d_k*n_heads, bias=False)  # 将Query向量的d_model隐藏层维度投影成n_head*d_k(头数量x头维度); 默认对最后一维进行线性变换
        self.w_k = nn.Linear(d_model, d_k*n_heads, bias=False)
        self.w_v = nn.Linear(d_model, d_v*n_heads, bias=False)
        self.fc = nn.Linear(n_heads*d_v, d_model, bias=False)   # 全连接层，将多头注意力拼接后的输出做线性变换(全连接层是线性层，将一个16x16x2变成512维，一般是CNN中压缩flattn步骤，用的是张量变换，而不是神经网络层)
        self.layernorm = nn.LayerNorm(d_model)                  # 残差连接后的归一化层(归一化: 使其均值为0， 方差为1)

    def forward(self, q, k, v, attention_mask):
        """
        Args:
            q: [batch_size, seq_len, d_model]
            k: [batch_size, seq_len, d_model]
            v: [batch_size, seq_len, d_model]
            attn_mask: [batch_size, seq_len, seq_len]
        Return:
            self.layernorm(output + residual): [batch_size, seq_len, d_model]  残差连接+归一化处理
            attn: [batch_size, n_heads, len_q, len_k]   注意力权重
        """
        residual, batch_size = q, q.size(0)     # residual: 残差
        q = self.w_q(q).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)    # 因为seq_len会变换, 所以不用固定值，因此这里不进行硬编码，直接用-1自动填充
        k = self.w_q(k).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        v = self.w_v(v).view(batch_size, -1, self.n_heads, self.d_v).transpose(1, 2)

        context, attn = ScaledDotProductAttention(self.d_k)(q, k, v, attention_mask)

        context = context.transpose(1, 2).reshape(batch_size, -1, self.n_heads*self.d_v)    # 拼接多头注意力输出 [batch_size, seq_len, n_heads*d_v]
        output = self.fc(context)   # 全连接层 [batch_size, seq_len, d_model]

        return self.layernorm(output + residual), attn  # (残差连接+归一化), 注意力权重


# 前馈神经网络层FFN
class PoswiseFeedForwardNet(nn.Module):
    """先升维再降维，中间用Relu激活函数，用来增强模型的非线性表达能力，学习更为抽象的特征
    Pos: 指逐位置的意思，即对序列中的每个位置都使用相同的前馈神经网络; (每次只对最后一维进行处理，不改变token的顺序和结构，不混合token位置间的信息)
    """
    def __init__(self, d_model, d_ff):
        super(PoswiseFeedForwardNet, self).__init__()
        self.fc = nn.Sequential(                        # 进行两层线性变换和ReLU激活函数，主要是为了增加模型的非线性表达能力
            nn.Linear(d_model, d_ff, bias=False),
            nn.ReLU(),
            nn.Linear(d_ff, d_model, bias=False)
        )
        self.layernorm = nn.LayerNorm(d_model)  # 归一化层

    def forward(self, inputs):
        residual = inputs   # 残差连接
        output = self.fc(inputs)    # 前馈神经网络计算
        return self.layernorm(output + residual)    # 残差连接 + 归一化


# 解码层: 解码层由一个多头注意力层和一个前馈神经网络层组成
class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, d_k, d_v):
        super(DecoderLayer, self).__init__()
        # 初始化"多头注意力层"对象
        self.attention = MultiHeadAttention(d_model, n_heads, d_k=d_k, d_v=d_v)
        # 初始化"前馈神经网络层"对象
        self.pos_ffn = PoswiseFeedForwardNet(d_model, d_ff)

    def forward(self, inputs, attention_mask):
        """
        Args:
            inputs: [batch_size, seq_len, d_model]  解码层的输入
            attention_mask: [batch_size, seq_len, seq_len] 注意力掩码
        Return:
            outputs: [batch_size, seq_len, d_model]  解码层的输出
            self_attn: [batch_size, n_heads, len_q, len_k]  注意力权重
        """
        ## outputs: [batch_size, seq_len, d_model]  进行多头注意力计算，全连接层，残差连接和归一化处理后的输出
        ## self_attn: [batch_size, n_heads, len_q, len_k]  多头注意力计算的注意力权重
        outputs, self_attn = self.attention(inputs, inputs, inputs, attention_mask)  # 多头注意力层
        ## outputs: [batch_size, seq_len, d_model]  前馈神经网络层FFN处理后的输出(增强了非线性表达能力)
        outputs = self.pos_ffn(outputs)
        return outputs, self_attn


# 解码器
## 解码器主要将多个解码层堆叠，形成一个特征提取链路。首先解码器接收输入的 Token，然后通过 Embedding 转为高维向量表示，由于注意力机制没有位置信息，因此这里还需要加上位置编码。
## 位置编码这里参照 GPT2 的做法，直接对位置再次进行 Embedding。这里你也可以换成固定位置编码、旋转位置编码进行实验。
# 1. 位置编码
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_pos, device):
        super(PositionalEncoding, self).__init__()
        self.device = device
        self.pos_embedding = nn.Embedding(max_pos, d_model) # 创建一个[max_pos, d_model]大小的位置嵌入矩阵

    def forward(self, inputs):
        seq_len = inputs.size(1)    # 输入序列的长度 
        pos = torch.arange(seq_len, dtype=torch.long, device=self.device)   # 生成位置序列:[0, 1, 2, ..., seq_len-1]
        # [seq_len] -> [batch_size, seq_len]
        pos = pos.unsqueeze(0).expand_as(inputs)    # 扩展位置序列，使其与输入序列的形状相同; [1, seq_len] -> [batch_size, seq_len]

        # 获取位置编码: [batch_size, seq_len, d_model]
        return self.pos_embedding(pos)


# 注意力子序列掩码
def get_attn_subsequence_mask(seq, device):
    """生成上三角矩阵掩码: 用来遮掩 Query的未来Token信息
    Args: seq: [batch_size, seq_len]
    """
    attn_shape = [seq.size(0), seq.size(1), seq.size(1)]    # [batch_size, seq_len, seq_len]
    # 生成一个上三角矩阵
    subsequence_mask = np.triu(np.ones(attn_shape), k=1)    # 取上三角，不包含主对角线
    subsequence_mask = torch.from_numpy(subsequence_mask).byte().to(device)  # 转为torch张量; .byte() 是因为 mask 常用 0/1 值。
    return subsequence_mask  # [batch_size, seq_len, seq_len]


# 拓展注意力掩码 维度与 注意力分数矩阵(attention_score)匹配
def get_attn_pad_mask(attention_mask):
    """生成PAD掩码: 用来遮掩掉PAD Token的信息(PAD: padding token，填充token-无意义，不应该参与attention计算，虽然不会影响loss，但是会影响计算图的效率);  因此不止要屏蔽上三角，还要屏蔽PAD
    """
    # attention_mask: [batch_size, len_seq]
    batch_size, len_seq = attention_mask.size()

    ## .eq(0): 把PAD(padding token, 对应mask中的0)的地方标记为1(True)，非PAD的地方标记为0(False)
    ## .unsqueeze(1)：扩展一个维度
    attention_mask = attention_mask.data.eq(0).unsqueeze(1)   # [batch_size, 1, len_seq]
    # 注意力分数的大小是 [batch_size, n_heads, len_q, len_q]
    # 所以这里要转换成 [batch_size, len_seq, len_seq] 大小
    return attention_mask.expand(batch_size, len_seq, len_seq)  # [batch_size, len_seq, len_seq]


class Decoder(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, d_k, d_v, vocab_size, max_pos, n_layers, device):
        super(Decoder, self).__init__()
        self.device = device
        # 将Token转为向量
        self.embedding = nn.Embedding(vocab_size, d_model)
        # 位置编码
        self.pos_encoding = PositionalEncoding(d_model, max_pos, device)
        # 解码层列表块
        self.layers = nn.ModuleList(DecoderLayer(d_model, n_heads, d_ff, d_k, d_v) for _ in range(n_layers))
    
    def forward(self, inputs, attention_mask):
        """
        Args:
            inputs: [batch_size, seq_len]
            attention_mask: [batch_size, seq_len]
        """
        outputs = self.embedding(inputs) + self.pos_encoding(inputs)        # Token Embedding + Position Embedding; [batch_size, seq_len, d_model]
        sunsequence_mask = get_attn_subsequence_mask(seq=inputs, device=self.device)   # 获得上三角矩阵掩码  [batch_size, seq_len, seq_len]
        if attention_mask is not None:
            # pad 掩码
            attention_mask = get_attn_pad_mask(attention_mask)  # [batch_size, seq_len, seq_len]
            # torch.gt(a, b) 的含义是逐元素比较：判断 a > b 是否成立，返回同形状的布尔张量（True/False）。
            ## 判断(attention_mask+sunsequence_mask) > 0; 同时屏蔽上三角+PAD
            attention_mask = torch.gt((attention_mask + sunsequence_mask), 0)
        else:
            attention_mask = sunsequence_mask.bool()
        # 计算每一层的结果
        self_attns = []
        for layer in self.layers:
            outputs, self_attn = layer(outputs, attention_mask)
            self_attns.append(self_attn)

        return outputs, self_attns


class GPTModel(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, d_k, d_v, vocab_size, max_pos, n_layers, device):
        super(GPTModel, self).__init__()
        # 解码器
        self.decoder = Decoder(d_model, n_heads, d_ff, d_k, d_v, vocab_size, max_pos, n_layers, device)
        # 映射为词表大小
        self.projection = nn.Linear(d_model, vocab_size)

    def forward(self, inputs, attention_mask=None):
        """
        Args:
            inputs: [batch_size, seq_len]
            attention_mask: [batch_size, seq_len]
        """
        # 最后一层解码器层输出, 注意力权重列表
        # outputs: [batch_size, seq_len, d_model];  self_attns: list of [batch_size, n_heads, len_q, len_k]
        outputs, self_attns = self.decoder(inputs, attention_mask)
        logits = self.projection(outputs)   # 映射为词表大小-每个词的得分; [batch_size, seq_len, vocab_size]
        
        # logits: 未经过 softmax 的“原始类别分数”;  经过.view()转换成二维向量， 方便loss
        return logits.view(-1, logits.size(-1)), self_attns  # [batch_size*seq_len, vocab_size], list of [batch_size, n_heads, len_q, len_k]


