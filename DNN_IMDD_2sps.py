
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from torch.autograd import Variable
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
import os


# 创建子类
class SubDataset(Dataset):
    # 初始化，定义数据内容和标签
    def __init__(self, Data, Label):
        self.Data = Data
        self.Label = Label

    # 返回数据集大小
    def __len__(self):
        return len(self.Data)

    # 得到数据内容和标签
    def __getitem__(self, index):
        data = torch.Tensor(self.Data[index])
        label = torch.Tensor(self.Label[index])
        return data, label


# 加载数据集
def get_data(power):
    # number of train and test datas
    num_train = int(2e4)
    num_test = int(1e4)
    num_all_datas = int(num_train + num_test)

    dir = 'data/data_IMDD_OBTB/tx_train_data_2sps_0.08.mat'
    r_map = loadmat(dir)['signal_scal_2sps']
    dir = 'data/data_IMDD_OBTB/rx_train_data_2sps_0.08.mat'
    training_seq = loadmat(dir)['dac_out_2sps']

    training_seq = np.convolve(training_seq[:, 0], np.array([1, 1]), "same")

    # normalize
    training_seq = training_seq/np.std(training_seq)


    # slide window
    window_size = memory_len
    data = np.zeros([num_all_datas, window_size], dtype=float)
    for i in range(num_all_datas):
        data[i, :] = r_map[i: i + window_size, 0]
    delay = int((window_size-1)*0.7)
    label = np.array(training_seq[delay: delay + num_all_datas]).reshape(-1, 1)

    # batch loader
    train_dataset = SubDataset(data[0:num_train], label[0:num_train])
    test_dataset = SubDataset(data[num_train:num_all_datas], label[num_train:num_all_datas])
    train_loader = DataLoader(train_dataset, shuffle=True, batch_size=train_batch_size, drop_last=True)
    test_loader  = DataLoader(test_dataset,   shuffle=True, batch_size=test_batch_size, drop_last=True)
    return train_loader, test_loader


def same_seeds(seed=3):
    torch.manual_seed(seed)
    np.random.seed(seed)  # Numpy module.
    # random.seed(seed)  # Python random module.
    # torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def train(epoch):
    model.train()
    loss_line=[]
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = Variable(data), Variable(target)
        # forward
        output = model(data)
        loss = criterion(output, target)
        # backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        loss_line.append(loss.item())
        if batch_idx % 100 == 0:
            print('Train Epoch: {} ({:.0f}%)\tLoss: {:.4f}'.format(
                epoch, 100. * batch_idx / len(train_loader), loss.item()))
    # plt.plot(loss_line, lw=0.5)
    # plt.show()


def test(isSave=False):
    model.eval()
    loss_line = []
    for data, target in test_loader:
        with torch.no_grad():
            data, target = Variable(data), Variable(target)
        output = model(data)
        # sum up batch loss
        loss = criterion(output, target)
        loss_line.append(loss.item())
        if isSave:
            outputs.append(output.data.numpy())

    test_loss = np.mean(np.array(loss_line))
    snr = 10 * np.log10(1/test_loss)
    snrs.append(snr)
    print('\nTest set: Average loss: {:.4f} SNR: {:.4f}\n'.format(
        test_loss, snr))




class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.l1 = nn.Linear(memory_len, 20)
        self.l2 = nn.Linear(20, 20)
        self.l3 = nn.Linear(20, 20)
        self.l4 = nn.Linear(20, 1)

        self.res = nn.Linear(memory_len, 1)

    def forward(self, x):
        x1 = F.leaky_relu(self.l1(x))
        # x1 = F.leaky_relu(self.l2(x1))
        # x1 = F.leaky_relu(self.l3(x1))
        x1 = self.l4(x1)
        x2 = self.res(x)
        return x1 + x2

def main():
    global optimizer

    # 如果test_flag=True,则加载已保存的模型
    if test_flag:
        # 加载保存的模型直接进行测试机验证，不进行此模块以后的步骤
        checkpoint = torch.load(log_model_dir)
        model.load_state_dict(checkpoint['model'])
        # optimizer.load_state_dict(checkpoint['optimizer'])
        start_epoch = checkpoint['epoch']
        test()
        return

    # 如果有保存的模型且加载模型，则在其基础上继续训练
    if os.path.exists(log_model_dir) and ctn_train:
        checkpoint = torch.load(log_model_dir)
        model.load_state_dict(checkpoint['model'])
        # optimizer.load_state_dict(checkpoint['optimizer'])
        start_epoch = checkpoint['epoch'] + 1
        print('加载 epoch {} 成功！'.format(start_epoch-1))

    else:
        print('从头开始训练！')
        start_epoch = 0


    for epoch in range(start_epoch, epochs):
        train(epoch)
        test()
        # 保存模型
        state = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'epoch': epoch}
        torch.save(state, log_dir + str(epoch) + '.pth')

        if epoch == epochs-1:
            optimizer = optim.SGD(filter(lambda p: p.requires_grad, model.parameters()), lr=lr/5, momentum=0.)
            for i in range(epoch + 1, epoch + 4):
                train(i)
                if i == epoch + 3:
                    test(True)
                else:
                    test(False)

if __name__ == "__main__":
    # save and load
    test_flag = False
    ctn_train = False
    log_model_dir = './logs/cigar_model_epoch20.pth'   # 模型加载路径
    log_dir = './logs/cigar_model_epoch'               # 模型保存路径

    # 训练参数
    lr = 0.5e-3
    train_batch_size = 32
    test_batch_size = int(1e4)
    epochs = 15

    # 通信系统参数
    memory_len = 301
    m = 2
    same_seeds()

    powers = list(np.linspace(0.08, 0.24, 17))
    snr_power = []
    for power in powers:
        train_loader, test_loader = get_data(power)
        model = Net()
        criterion = nn.MSELoss(reduce=True, size_average=True)
        # optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.)
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
        snrs=[]
        outputs = []
        main()

        plt.plot(snrs, lw=0.5)
        plt.show()
        snr_power.append(snrs)
        # filepath = str(power)+'_output'+'.xls'
        # save_matrix2_excel(np.array(outputs), filepath)
    file = open('DNN1_snrs.txt', 'w')
    file.write(str(snr_power))
    file.close()


