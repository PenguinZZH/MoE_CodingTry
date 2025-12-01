# -*- coding: utf-8 -*-
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tokenizer import Tokenizer
from model import GPTModel
from qa_dataset import QADataset
from tqdm import tqdm
import time,sys,os


def train_model(model, train_loader, val_loader, optimizer, criterion, device, num_epochs, model_output_dir, writer):
    """模型训练函数
    Args:
        model: 待训练模型
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        optimizer: 优化器
        criterion: 损失函数
        device: 设备 (CPU 或 GPU)
        num_epochs: 训练轮数
        model_output_dir: 模型保存目录
        writer: TensorBoard 写入器
    """ 
    batch_step = 0  # 全局步数计数器
    best_val_loss = float('inf')    # 最佳验证损失初始化为无穷大
    for epoch in range(num_epochs):
        time1 = time.time()
        model.train()   # 设置模型为训练模式
        for index, data in enumerate(tqdm(train_loader, file=sys.stdout, desc="Train Epoch: " + str(epoch))):
            input_ids = data['input_ids'].to(device, dtype=torch.long)
            attention_mask = data['attention_mask'].to(device, dtype=torch.long)
            labels = data['labels'].to(device, dtype=torch.long)
            optimizer.zero_grad()
            outputs, dec_self_attns = model(input_ids, attention_mask)  # 前向传播; outputs:输出张量, dec_self_attns:自注意力权重
            loss = criterion(outputs, labels.view(-1))                  # 损失
            loss.backward()     # 反向传播
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)       # 梯度裁剪，防止梯度爆炸
            optimizer.step()    # 优化器更新参数
            writer.add_scalar('Loss/train', loss, batch_step)           # 记录训练损失到 TensorBoard
            batch_step += 1
            # 每100轮打印一次loss
            if index & 100 == 0 or index == len(train_loader) - 1:
                time2 = time.time()
                tqdm.write(f"{index}, epoch: {epoch} -loss: {str(loss)} ; lr: {optimizer.param_groups[0]['lr']} ;each step's time spent: {(str(float(time2 - time1) / float(index + 0.0001)))}")

        # 验证
        model.eval()    # 设置模型为评估模式
        val_loss = validate_model(model, criterion, device, val_loader)
        writer.add_scalar('Loss/val', val_loss, epoch)    # 记录验证损失到 TensorBoard
        print(f"val loss: {val_loss} , epoch: {epoch}")
        # 保留最优模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_path = os.path.join(model_output_dir, "best.pt")
            print("Save Best Model to ", best_model_path, ", epoch: ", epoch)
            torch.save(model.state_dict(), best_model_path)
        # 保留当前模型
        last_model_path = os.path.join(model_output_dir, "last.pt")
        print("Save Last Model To ", last_model_path, ", epoch: ", epoch)
        torch.save(model.state_dict(), last_model_path)


def validate_model(model, criterion, device, val_loader):
    """
    """
    running_loss = 0.0
    with torch.no_grad():
        for _, data in enumerate(tqdm(val_loader, file=sys.stdout, desc="Validation Data")):
            input_ids = data["input_ids"].to(device, dtype=torch.long)
            attention_mask = data["attention_mask"].to(device, dtype=torch.long)
            labels = data["labels"].to(device, dtype=torch.long)
            outputs, dec_self_attns = model(input_ids, attention_mask)
            loss = criterion(outputs, labels.view(-1))
            running_loss += loss.item()
    return running_loss / len(val_loader)


def main():
    # 训练/验证集
    train_json_path = "data/train.json"     # 训练集
    val_json_path = "data/val.json"        # 验证集
    # 分词器-词表
    vocab_path = "data/vocab.json"       # 词表

    max_length = 120    # 最大长度
    epochs = 15         # 训练轮数
    batch_size = 128    # 训练一个批次的大小
    lr = 1e-4           # 学习率     
    model_output_dir = "output"  # 模型保存目录
    logs_dir = "logs"   # 日志记录目标
    # 设备
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # 加载分词器
    tokenizer = Tokenizer(vocab_path)
    # 模型参数
    model_param = {
        "d_model": 768,     # 嵌入层大小
        "n_heads": 8,       # 多头注意力的头数
        "d_ff": 2048,       # 前馈神经网络大小
        "d_k": 64,          # K的大小
        "d_v": 64,          # V的大小
        "vocab_size": tokenizer.get_vocab_size(),  # 词表大小
        "max_pos": 1800,    # 位置编码长度
        "n_layers": 6,      # 解码层数量
        "device": device,   # 设备
    }

    model = GPTModel(**model_param)
    print("Start Load Train Data...")
    train_params = {
        "batch_size": batch_size,
        "shuffle": True,            # 是否将数据打乱
        "num_workers": 4,           # 使用4个子进程加载数据
    }
    # 创建数据集
    training_set = QADataset(train_json_path, tokenizer, max_length)
    # 创建数据加载器
    training_loader = DataLoader(training_set, **train_params)
    print("Start Load Validation Data...")

    val_params = {
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": 4,
    }
    val_set = QADataset(val_json_path, tokenizer, max_length)
    val_loader = DataLoader(val_set, **val_params)
    # 日志记录器
    writer = SummaryWriter(logs_dir)
    # 优化器
    optimizer = torch.optim.AdamW(params=model.parameters(), lr=lr)
    # 损失函数
    criterion = torch.nn.CrossEntropyLoss(ignore_index=0).to(device)  # 忽略填充标记的损失计算
    model = model.to(device)

    # 开始训练
    print("Start Training...")
    train_model(
        model=model,
        train_loader=training_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        num_epochs=epochs,
        model_output_dir=model_output_dir,
        writer=writer,
    )
    writer.close()


if __name__ == '__main__':
    main()  






