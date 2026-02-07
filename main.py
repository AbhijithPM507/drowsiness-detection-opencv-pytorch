import torch
from torchvision import datasets,transforms
from torch.utils.data import DataLoader,random_split
import matplotlib.pyplot as plt
import torch.nn as nn
import torch.nn.functional as F

transform=transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((24,24)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5],std=[0.5])
])

full_dataset=datasets.ImageFolder(
    root='Data',
    transform=transform
)

# print("Classes found:", full_dataset.classes)

total=len(full_dataset)
train_size=int(0.8 * total)
test_size=total - train_size

train_data,test_data = random_split(
    full_dataset,
    [train_size,test_size]
)

train_loader=DataLoader(train_data,batch_size=32,shuffle=True)
test_loader=DataLoader(test_data,batch_size=32,shuffle=False)

print(train_data.class_to_idx)


images, labels = next(iter(train_loader))
img=images[0].squeeze().numpy()
label=labels[0].item()

# plt.imshow(img,cmap='gray')
# plt.title('Closed' if label==0 else 'Open')
# plt.show()

class EyeCNN(nn.Module):
    def __init__(self):
        super(EyeCNN , self).__init__()
        
        self.conv1=nn.Conv2d(1,32,kernel_size=3)
        self.conv2=nn.Conv2d(32,64,kernel_size=3)

        self.pool=nn.MaxPool2d(2,2)
        
        self.fc1=nn.Linear(64*4*4,128)
        self.fc2=nn.Linear(128,1)
        
    def forward(self,x):
        x=self.pool(F.relu(self.conv1(x)))
        x=self.pool(F.relu(self.conv2(x)))
        
        x=x.view(x.size(0),-1)
        x=F.relu(self.fc1(x))
        x=torch.sigmoid(self.fc2(x))
        
        return x
    
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model=EyeCNN().to(device)

loss_fn=nn.BCELoss()
optimizer=torch.optim.Adam(model.parameters(),lr=0.001)

print("Training is starting...\n")

epochs=20
for epoch in range(epochs):
    model.train()
    running_loss=0
    correct=0
    total=0
    
    for images,labels in train_loader:
        images=images.to(device)
        labels=labels.to(device).float().unsqueeze(1)
        
        optimizer.zero_grad()
        output=model(images)
        loss=loss_fn(output,labels)
        loss.backward()
        optimizer.step()
        
        running_loss+=loss.item()
        
        predicted=(output > 0.5).float()
        correct+=(predicted==labels).sum().item()
        total+=labels.size(0)
        
    train_acc=100 * correct/total
    print(f"Epoch : {epoch+1}\nLoss : {running_loss}\nTraining accuracy: {train_acc}")
    
    
model.eval()
correct=0
total=0

with torch.no_grad():
    for images,labels in test_loader:
        images=images.to(device)
        labels=labels.to(device).float().unsqueeze(1)
        
        output=model(images)
        predicted=(output > 0.5).float()
        correct+=(predicted==labels).sum().item()
        total+=labels.size(0)
        
test_acc=100 * correct/total
print(f"Testing accuracy: {test_acc}")

torch.save(model.state_dict(),'eye_state_model.pth')
print('Model saved succesfully')
    

