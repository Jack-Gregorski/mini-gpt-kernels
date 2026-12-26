import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets
from torchvision.transforms import v2
import matplotlib.pyplot as plt
import numpy as np

train_data = datasets.MNIST(root='data',
    train=True,
    download=True,
    transform=v2.ToTensor())

test_data = datasets.MNIST(root='data',
    train=False,
    download=True,
    transform=v2.ToTensor())

#split train data into train and validation sets
train_size = int(0.8 * len(train_data))
validation_size = len(train_data) - train_size
train_data, validation_data = torch.utils.data.random_split(train_data, [train_size, validation_size])

train_loader = DataLoader(dataset=train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(dataset=test_data, batch_size=64, shuffle=False)
validation_loader = DataLoader(dataset=validation_data, batch_size=64, shuffle=False)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class MNISTModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = torch.nn.Flatten()
        self.fc1 = torch.nn.Linear(28*28, 128)
        self.relu = torch.nn.ReLU()
        self.fc2 = torch.nn.Linear(128, 10)

    def forward(self, x):
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

model = MNISTModel().to(device)


optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

epochs = 5

use_amp = device.type == 'cuda' and torch.cuda.is_available()
scaler = torch.amp.GradScaler('cuda',enabled=use_amp)

total_steps = epochs * len(train_loader)
warmup_steps = int(0.1 * total_steps)
warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=warmup_steps)
decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps, eta_min=0.0001)
scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup, decay], milestones=[warmup_steps])
loss_fn = torch.nn.CrossEntropyLoss()



best_validation_loss = float('inf')
for epoch in range(epochs):
    model.train()
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()

        with torch.amp.autocast('cuda', dtype=torch.float16, enabled=use_amp):
            output = model(data)
            loss = loss_fn(output, target)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        scheduler.step()

    model.eval()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in validation_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += loss_fn(output, target).item() * data.size(0)
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
        if test_loss < best_validation_loss:
            best_validation_loss = test_loss
            torch.save(model.state_dict(), 'best_model.pth')

    test_loss /= len(validation_loader.dataset)
    accuracy = 100. * correct / len(validation_loader.dataset)

    print(f'Epoch: {epoch+1}, Test Loss: {test_loss:.4f}, Accuracy: {accuracy:.2f}%')