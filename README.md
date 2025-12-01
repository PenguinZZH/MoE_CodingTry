# README
该代码库基于https://mp.weixin.qq.com/s/hha33dv5yISvlV_cFd5baA?scene=310#wechat_redirect教程进行开发
1. 通过Pytorch手搓MoE模型，从零构建 网络结构、构建词表、训练一个GPT对话模型 
2. 模型整体为"Transformer-Decoder-Only"作为核心架构，由多个相同层堆叠而成。每层包括"自注意力机制"、"位置编码"、"前馈神经网络FFN"等构成，最终实现一个Chat Model.