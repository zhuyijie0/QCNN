import pennylane as qml
import torch
import torch.nn as nn
import torch.utils.data as Data
import torchvision.transforms as transforms

from torch import optim


from torchvision.datasets import ImageFolder
#import matplotlib.pyplot as plt


import os

from model.v_quanvolution_48 import VQuantumNet

if __name__ == '__main__':
    os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

    batch_size = 15
    total_epoch = 30
    lr = 0.0001
    classes_num = 15

    data_transform = transforms.Compose(
        [transforms.Resize((48, 48)), transforms.Grayscale(num_output_channels=1), transforms.ToTensor(), transforms.Normalize(mean=[0.5], std=[0.5])])
    dataset_yale_train = ImageFolder("data/yalefaces/train_data", transform = data_transform)
    train_loader = Data.DataLoader(dataset=dataset_yale_train, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    dataset_yale_test = ImageFolder("data/yalefaces/test_data", transform = data_transform)
    test_loader = Data.DataLoader(dataset=dataset_yale_test, batch_size=batch_size, shuffle=True)

    dev = qml.device("default.qubit", wires=4)

    cuda_gpu = torch.cuda.is_available()

    device = torch.device("cpu" if torch.cuda.is_available() else "cpu")


    print(torch.__version__)
    print(torch.version.cuda)




    model = VQuantumNet()
    model = model.to(device)


    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    total_step = len(train_loader)

    train_loss = 0
    train_acc = 0
    num_correct= 0


    Loss_list = []
    Accuracy_list = []


    for epoch in range(total_epoch):
        for i, data in enumerate(train_loader):
            images,labels = data
            print(i)

            images = images.to(device)
            labels = labels.to(device)

            print("Input size:", images.size())

            outputs = model(images)
            print("Output size:", outputs.size())
            loss = criterion(outputs, labels)

            # Backward and optimize.
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if (i + 1) % 8 == 0:
                print('Epoch [{}/{}], Step [{}/{}], Loss: {:.4f}'
                    .format(epoch + 1, 10, i + 1, total_step, loss.item()))
                train_loss += float(loss.item())
                Loss_list.append(train_loss)
                pred = outputs.argmax(dim=1)
                num_correct += torch.eq(pred, labels).sum().float().item()
                Accuracy_list.append(num_correct/ (len(dataset_yale_test)))



    torch.save(model.state_dict(), 'params_v_quan_pro_orgin_48.pkl')



